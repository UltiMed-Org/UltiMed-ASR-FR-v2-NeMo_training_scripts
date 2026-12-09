"""Transcribe NeMo manifests under one audio augmentation, keeping the beam n-best list.

Built for regex mining (UltiMed-ASR-FR-v2-regex-fixes): the more distinct wrong spellings
the model produces for each label, the more fix rules the mining can learn. Two levers
add spellings without new audio:

  * augmentation: the same clip slowed down, sped up, through a cheap mic and a codec,
    in a room, or with a different voice pitch makes the model err differently;
  * beam n-best: ranks 2..N are the spellings the model almost wrote.

Augmentations (``--aug``, one per run, seeded per clip so a rerun gives the same audio):

  clean  none
  slow   time stretch to 0.80 to 0.90 of the speed, pitch kept (real dictation is about
         25% slower than TTS)
  fast   time stretch to 1.10 to 1.20
  mic    high-pass 150 to 300 Hz, low-pass 3.4 to 7 kHz, Opus round trip at 12 to 24 kbit/s
  room   convolution with a random room impulse response from the training config's
         RIR manifest, then white noise at 15 to 30 dB SNR
  voice  pitch shifted by -2 to -1 or +1 to +2 semitones, tempo kept

Everything runs in the DataLoader workers without spawning processes (soundfile, scipy,
librosa, and libopus through ctypes): one ffmpeg per clip capped the run at about RTFx
130 to 300 on 12 cores, mostly in process start-up and ffmpeg's resampler.

Output, one line per clip: ``{"audio": <absolute path>, "aug": <name>, "nbest": [[text,
score], ...]}``, best first. Resumable: clips already in the output are skipped.
``perso/explode_nbest.py`` turns it into the ``{"audio", "hyp"}`` files the mining reads.

Run from the NeMo repo root:
    ./.venv/bin/python perso/transcribe_augmented.py --nemo <model.nemo> --aug slow \\
        --beam 4 --out <out.jsonl> <manifest> [<manifest> ...]

This file was written by Claude Code.
"""
import argparse
import ctypes
import ctypes.util
import json
import os
import sys
import time
import zlib
from functools import lru_cache
from math import gcd
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf, open_dict
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

sys.path.insert(0, ".")
sys.path.insert(0, "perso")

SR = 16000
AUGS = ("clean", "slow", "fast", "mic", "room", "voice")
RIR_MANIFEST = "perso/downloaded_datasets_ignore-backups/RIR/processed/rir.json"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifests", nargs="+")
    p.add_argument("--nemo", required=True, help=".nemo model to transcribe with")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--aug", default="clean", choices=AUGS)
    p.add_argument("--beam", default=4, type=int, help="beam size; 1 = greedy (one hypothesis)")
    p.add_argument("--batch-sec", default=900.0, type=float,
                   help="audio seconds per batch (after the tempo change)")
    p.add_argument("--workers", default=10, type=int, help="audio decoding processes")
    p.add_argument("--limit", default=0, type=int, help="only the first N clips to do (benchmarks)")
    p.add_argument("--no-cuda-graphs", action="store_true",
                   help="beam search without CUDA graphs (slower; the slow pass once hit a CUDA illegal memory access with them)")
    return p.parse_args()


def read_todo(manifests, done, limit):
    """Return [(absolute audio path, duration)] not yet in ``done``, in manifest order."""
    todo = []
    for m in manifests:
        base = Path(m).resolve().parent
        for line in open(m):
            r = json.loads(line)
            a = r["audio_filepath"]
            a = a if os.path.isabs(a) else os.path.normpath(base / a)
            if a not in done:
                done.add(a)
                todo.append((a, float(r["duration"])))
    return todo[:limit] if limit else todo


@lru_cache(maxsize=4096)
def load_pcm(path):
    """Read ``path`` as 16 kHz mono float32 (cached: the room RIRs are reused across clips)."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return x.astype(np.float32)


class Opus:
    """Opus encode then decode at 16 kHz through libopus (ctypes), 20 ms frames."""
    FRAME = SR // 50
    lib = None

    @classmethod
    def roundtrip(cls, x, bitrate):
        if cls.lib is None:
            lib = ctypes.CDLL(ctypes.util.find_library("opus") or "libopus.so.0")
            lib.opus_encoder_create.restype = ctypes.c_void_p
            lib.opus_decoder_create.restype = ctypes.c_void_p
            lib.opus_encode_float.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                              ctypes.c_void_p, ctypes.c_int32]
            lib.opus_decode_float.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
                                              ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.opus_encoder_destroy.argtypes = lib.opus_decoder_destroy.argtypes = [ctypes.c_void_p]
            cls.lib = lib
        lib, err = cls.lib, ctypes.c_int()
        enc = lib.opus_encoder_create(SR, 1, 2048, ctypes.byref(err))  # 2048 = OPUS_APPLICATION_VOIP
        dec = lib.opus_decoder_create(SR, 1, ctypes.byref(err))
        lib.opus_encoder_ctl(ctypes.c_void_p(enc), 4002, ctypes.c_int32(int(bitrate)))  # OPUS_SET_BITRATE
        lib.opus_encoder_ctl(ctypes.c_void_p(enc), 4010, ctypes.c_int32(3))  # OPUS_SET_COMPLEXITY, 10 is 2x slower
        n = -(-len(x) // cls.FRAME) * cls.FRAME
        pcm = np.zeros(n, dtype=np.float32)
        pcm[: len(x)] = x
        out = np.zeros(n, dtype=np.float32)
        buf = ctypes.create_string_buffer(4000)
        for k in range(0, n, cls.FRAME):
            nb = lib.opus_encode_float(enc, pcm[k:].ctypes.data, cls.FRAME, buf, 4000)
            lib.opus_decode_float(dec, buf, nb, out[k:].ctypes.data, cls.FRAME, 0)
        lib.opus_encoder_destroy(enc)
        lib.opus_decoder_destroy(dec)
        return out[: len(x)]


class AugDataset(torch.utils.data.Dataset):
    def __init__(self, items, aug):
        self.items, self.aug = items, aug
        self.rirs = None
        if aug == "room":
            self.rirs = [json.loads(l)["audio_filepath"] for l in open(RIR_MANIFEST)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path = self.items[i][0]
        rng = np.random.default_rng(zlib.crc32(f"{self.aug}:{path}".encode()))
        return self.load(path, rng), i

    def load(self, path, rng):
        aug = self.aug
        x = load_pcm.__wrapped__(path)  # uncached: only the room RIRs are worth caching
        if aug == "clean":
            return x
        if aug in ("slow", "fast"):
            lo, hi = (0.80, 0.90) if aug == "slow" else (1.10, 1.20)
            return librosa.effects.time_stretch(x, rate=rng.uniform(lo, hi)).astype(np.float32)
        if aug == "voice":
            steps = rng.uniform(1, 2) * (1 if rng.random() < 0.5 else -1)
            return librosa.effects.pitch_shift(x, sr=SR, n_steps=steps).astype(np.float32)
        if aug == "mic":
            hp = butter(4, rng.uniform(150, 300), "highpass", fs=SR, output="sos")
            lp = butter(6, rng.uniform(3400, 7000), "lowpass", fs=SR, output="sos")
            y = sosfilt(lp, sosfilt(hp, x)).astype(np.float32)
            return Opus.roundtrip(y, rng.uniform(12000, 24000))
        if aug == "room":
            rir = load_pcm(self.rirs[rng.integers(len(self.rirs))])
            rir = rir[int(np.argmax(np.abs(rir))):]  # start at the direct path, like shift_impulse
            rir = rir / (np.linalg.norm(rir) + 1e-9)
            y = fftconvolve(x, rir)[: len(x)]
            y *= np.sqrt(np.mean(x ** 2) / (np.mean(y ** 2) + 1e-12))
            snr = rng.uniform(15, 30)
            noise = rng.standard_normal(len(y)).astype(np.float32)
            y += noise * np.sqrt(np.mean(y ** 2) / 10 ** (snr / 10))
            return np.clip(y, -1, 1).astype(np.float32)
        raise ValueError(aug)


def batches(items, aug, batch_sec):
    """Index lists of similar-length clips, longest first, each under ``batch_sec`` of audio."""
    stretch = {"slow": 1 / 0.8, "fast": 1 / 1.1}.get(aug, 1.0)
    order = sorted(range(len(items)), key=lambda i: -items[i][1])
    out, cur = [], []
    for i in order:
        # padded cost = longest clip (the first one, list is sorted) x batch size
        if cur and items[cur[0]][1] * stretch * (len(cur) + 1) > batch_sec:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def collate(batch):
    lens = torch.tensor([len(x) for x, _ in batch])
    sig = torch.zeros(len(batch), int(lens.max()))
    for k, (x, _) in enumerate(batch):
        sig[k, : len(x)] = torch.from_numpy(x)
    return sig, lens, [i for _, i in batch]


def load_model(nemo, beam, cuda_graphs=True):
    from evaluate_checkpoint import load_model as load_ckpt  # also applies the torch.load shim
    model, _ = load_ckpt(OmegaConf.create({}), nemo)
    dec = OmegaConf.create(OmegaConf.to_container(model.cfg.decoding, resolve=True))
    with open_dict(dec):
        if beam > 1:
            dec.strategy = "malsd_batch"
            dec.beam.beam_size = beam
            dec.beam.return_best_hypothesis = False
            dec.beam.allow_cuda_graphs = cuda_graphs
        else:
            dec.strategy = "greedy_batch"
    model.change_decoding_strategy(dec, verbose=False)
    return model.eval().cuda()


def main():
    a = parse_args()
    done = {json.loads(l)["audio"] for l in open(a.out)} if a.out.exists() else set()
    items = read_todo(a.manifests, done, a.limit)
    total_sec = sum(d for _, d in items)
    print(f"{len(items)} clips, {total_sec / 3600:.1f} h to transcribe (aug={a.aug}, beam={a.beam})", flush=True)
    if not items:
        return
    model = load_model(a.nemo, a.beam, cuda_graphs=not a.no_cuda_graphs)
    loader = torch.utils.data.DataLoader(
        AugDataset(items, a.aug), batch_sampler=batches(items, a.aug, a.batch_sec),
        num_workers=a.workers, collate_fn=collate, prefetch_factor=4, persistent_workers=False)
    t0, sec_done, n_done = time.time(), 0.0, 0
    with open(a.out, "a") as out, torch.inference_mode():
        for sig, lens, idx in loader:
            sig, lens = sig.cuda(non_blocking=True), lens.cuda(non_blocking=True)
            feats, flen = model.preprocessor(input_signal=sig, length=lens)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc, elen = model.encoder(audio_signal=feats, length=flen)
            hyps = model.decoding.rnnt_decoder_predictions_tensor(enc.float(), elen, return_hypotheses=False)
            for i, h in zip(idx, hyps):
                nb = h if isinstance(h, list) else [h]
                nbest = [[x.text, round(float(x.score), 3)] for x in nb]
                out.write(json.dumps({"audio": items[i][0], "aug": a.aug, "nbest": nbest}, ensure_ascii=False) + "\n")
            out.flush()
            n_done += len(idx)
            sec_done += sum(items[i][1] for i in idx)
            el = time.time() - t0
            print(f"{n_done}/{len(items)} clips, {sec_done / 3600:.2f} h audio in {el / 60:.1f} min, "
                  f"RTFx {sec_done / el:.0f}, ETA {(total_sec - sec_done) / max(sec_done, 1) * el / 3600:.2f} h",
                  flush=True)


if __name__ == "__main__":
    main()
