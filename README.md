# UltiMed-ASR-FR-v2: NeMo training scripts

Part of [UltiMed-Org](https://github.com/UltiMed-Org), which lists every UltiMed repository, dataset and model.

> [!WARNING]
> **v2.1 replaces v2; use the v2.1 recipe, not the v2 one.** The v2 model did worse than the [v1 model](https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-ultra-UltiMed-v1-onnx) on real human dictation (example: "la prescription venlafaxine" came out as "la prescription devant l'accès"): it leaned on the sentence templates of the training text instead of the audio. v1 and v2 trained on the same label texts (v2 only re-voiced them), and the cause was the v2 recipe: peak learning rate 1e-4 instead of v1's 2e-5, and Common Voice rehearsal in French only instead of six languages. [UltiMed v2.1](https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-ultra-UltiMed-v2.1-onnx) (2026-12-07) is a retrain on the same v2 audio with v1's recipe plus speed perturbation: `perso/training_config.yaml` (lr 2e-5, per-token loss weighting) with the overrides in [`perso/v2.1_overrides.txt`](perso/v2.1_overrides.txt) (38 s cap, `train.drugs.jsonl` listed three times on top of `train.jsonl`, Common Voice rehearsal in fr/en/de/it/sv-SE/fi, `speed` perturbation 0.95 to 1.2 at p 0.5), run as `./training_start.sh $(cat perso/v2.1_overrides.txt)`, 20k steps, last checkpoint. The original run also passed `model.spec_augment.time_masks=5`, which had no effect then (the SpecAugment block was not applied before commit 66e80fe7fa, so the pretrained 2 x 27 freq + 10 x 0.05 time masks were used); the config now holds exactly those values, so the override is left out. Pair the model with the [UltiMed regex fixes](https://github.com/UltiMed-Org/UltiMed-ASR-FR-v2-regex-fixes).

> [!IMPORTANT]
> **Want faster improvements?** This project is entirely self-funded on my minimum-wage salary, and every training run competes for a single consumer GPU. If you or your organisation can donate an **RTX 5090**, or the money to buy one second-hand, it would directly speed up the next versions of the dataset and the fine-tuned models. Reach out via [olicorne.org](https://olicorne.org) or open an issue on this repository.

> [!WARNING]
> **This documentation was written by an AI agent (Claude Code) and very likely contains some
> degree of hallucination.** Treat it as a guided tour, not as a specification: the code, the
> configs and the commit history are the source of truth, and where they disagree with a
> sentence below, they win.
>
> It is written this way on purpose. I published this to be useful to other people, and I cannot
> afford the time to document all of it properly by hand. The expected way to onboard is to point
> an LLM at the repository and have it check every claim against the actual files, which is also
> how it was written. If you find something wrong, an issue is welcome.

**This repository is a fork of [NVIDIA-NeMo/NeMo](https://github.com/NVIDIA-NeMo/NeMo).**
It is not a general-purpose NeMo distribution and it is not maintained as one. It exists to
document, reproducibly, how the UltiMed v2 and [v2.1](https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-ultra-UltiMed-v2.1-onnx) models
were fine-tuned: the patches NeMo needed, the training configuration, and the reasoning behind
both. If you want NeMo itself, go upstream.

Everything here sits on top of upstream commit
[`6442018984`](https://github.com/NVIDIA-NeMo/NeMo/commit/644201898480ec8c8d0a637f0c773825509ac4dc)
(`[TTS][MagpieTTS] Longform TTS using MagpieTTS (#15210)`, 2025-12-23). That is the exact tree
the released model was trained on. The branch has deliberately **not** been rebased onto a newer
NeMo: the patches below were never tested against anything else, and the point of this repo is to
record what actually ran.

## Contents

- [What each patch does](#what-each-patch-does)
- [Reproducing](#reproducing)
- [Reading the tree](#reading-the-tree)
- [What is deliberately not in this repo](#what-is-deliberately-not-in-this-repo)
- [Credits and licence](#credits-and-licence)

## What each patch does

The history is squashed into one commit per coherent change, oldest first. Individual commits are
not each independently runnable (the config that ties everything together arrives last); only the
branch tip is a working tree. Each commit message explains the why at length.

1. **`asr: batch by duration cost instead of clip count`**
   The RNNT/TDT joint builds a dense `[B, T, U, V]` lattice, so a clip's memory cost grows with the
   *square* of its duration and a fixed batch size has to be sized for the worst clip in the
   manifest. `DurationCostBatchSampler` packs each batch to a memory budget instead. Fitted against
   ten measured OOM points on a 24 GB card. Net effect on the real corpus: 1.56x throughput *and*
   96.6% of corpus hours kept instead of 86.8%.

2. **`optim: add AdamSPD (Selective Projection Decay)`**
   AdamW decays toward zero, which is the wrong direction when the goal is to not forget the
   pretrained multilingual model. SPD decays toward the pretrained weights, selectively. Includes
   the sign fix for a bug where two errors cancelled and *no decay was ever applied*, so every
   `weight_decay` value produced bit-identical runs.

3. **`metrics: normalised WER and per-source macro averaging`**
   Score after normalising casing, punctuation and number/unit spelling, and weight each validation
   source equally, so a 30-minute real-speech set counts as much as a multi-hour synthetic one.

4. **`finetune: cached-encoder training path and latent augmentation`**
   The training entry point (`examples/asr/speech_to_text_finetune_cached.py`, used for both modes),
   plus an optional path that freezes the lower encoder layers and precomputes their output. Because
   a frozen prefix means waveform augmentors no longer reach the trainable part, augmentation is
   applied in latent space instead.

5. **`config: audit that every setting is actually read, and crash if not`**
   Six settings in the config turned out to do nothing, and all six looked correct in the file. Two
   layers: reject any key nothing read, then re-read the settings that matter back off the objects
   that were actually built. Runs before the first training step, because these are expensive to
   discover on day five of a six-day run.

6. **`export: opt-in web-export encoder flags and ONNX exporter`**
   Off-by-default encoder export flags that make the exported encoder usable under onnxruntime-web, plus the
   exporter and the in-domain int8 calibration set. Originally a mask-free graph with a padded-batch NaN tripwire
   (batch 1 or equal-length batches only); since 2026-10-02 a key-only additive padding bias instead
   (`export_key_pad_mask`: one Add per layer, bit-identical at batch 1, correct for mixed-length batches), plus the
   runtime relative-position encoding. Changed with Claude Code.

7. **`data: corpus preparation, rehearsal sets and the manifests`**
   Everything that builds the manifests: the LLM-generated in-domain sentence sets, the FLEURS and
   Common Voice rehearsal material used to measure and limit forgetting, and the UltiMed validation
   slices.

   French rehearsal labels are written the UltiMed way (numbers in digits: `vingt et un` -> `21`,
   `mille neuf cent quatre-vingt-dix` -> `1990`, `95 %`), using the rules of
   [UltiMed-ASR-FR-v2-scripts](https://github.com/UltiMed-Org/UltiMed-ASR-FR-v2-scripts)
   imported rather than copied (`perso/ultimed_scripts.py`, added with Claude Code; only the general-French subset, the medical spelling rules misfire on Common Voice). That repo must be
   cloned next to this one (in a folder still named `UltiMed-ASR-FR-v1-scripts`, which is the default `perso/ultimed_scripts.py` looks for), or its path exported as `ULTIMED_SCRIPTS_DIR` in the shell that runs
   `perso/prepare_commonvoice_rehearsal.py` or `perso/renormalize_manifests.py --convert-number-words fr`.

8. **`train: launcher, training config and notes`** (this commit)
   `training_start.sh`, `tensorboard_start.sh`, the full annotated `perso/training_config.yaml`, and
   the engineering notes.

## Reproducing

```bash
git clone https://github.com/UltiMed-Org/UltiMed-ASR-FR-v2-NeMo_training_scripts
cd UltiMed-ASR-FR-v2-NeMo_training_scripts
uv venv --python=3.10.12 .venv
# exact versions of the venv that trained the models, minus nemo-toolkit itself
tail -n +3 perso/working_pip_list_2026-11-30 | awk '$1!="nemo-toolkit"{print $1"=="$2}' > /tmp/pins.txt
uv pip install --python .venv/bin/python -r /tmp/pins.txt
# this fork, editable: the training script imports modules that only exist here
# (asr_batching, data_leak_check, ...), so the PyPI nemo_toolkit does not work
uv pip install --python .venv/bin/python -e ".[asr]" -c /tmp/pins.txt

cp .env.example .env      # set NEMO_EXP_DIR to a path on a drive with ~22 GB free per run
./training_start.sh
```

`perso/working_pip_list_2026-11-30` is the `uv pip list` of the venv rebuilt that way on 2026-11-30 (with Claude Code) after the original one was lost; it trained the v2.1 attribution run. `perso/obsolete/working_pip_list` is the list of the venv that produced the v1 release (same pins, NeMo 2.5.3 before the fork moved to 2.7.0rc0). Keep the `onnx<1.19` cap if
you re-lock: 1.19 hard-imports `ml_dtypes.float4_e2m1fn`, which the `numpy<2` pin makes
unsatisfiable, and NeMo then fails to import at all.

Trained on a single RTX 3090 Ti (24 GB). The VRAM budget in the config is fitted to that card;
read the comments around `cost_batching` in `perso/training_config.yaml` before changing
`max_duration` or `cost_batching.budget`, which are coupled, and re-run
`NEMO_EXP_DIR=/tmp/oom_check ./perso/oom_margin_check.sh` afterwards.

Validation was checked separately rather than argued about, because `compute_eval_loss` defaults
to true and validation therefore builds the same joint lattice training does. Nine of the fifteen
validation sets score above the 15000 training budget on the cost model (worst: `fleurs_it` at
37344), and `num_sanity_val_steps` cannot catch a problem there because validation sets have
`shuffle: false`, so the sanity pass sees the *first* batches rather than the longest ones. A
validation OOM would land about 3.5 h in, before the first checkpoint exists. Measured instead
(2026-08-22, with Claude Code) on a fixture holding the two longest batches of every one of the
15 validation sets, run after one training batch so the optimizer state is resident: exit 0,
peak 21363 of 24564 MiB, no OOM, all 15 dataloaders completed. Validation is the cheaper phase
despite the longer clips. Re-run that check if the validation batch sizes or manifests change.

## Reading the tree

Four entries in `perso/` look like duplicates of files that also live in the normal NeMo layout:
`cached_encoder_dataset.py`, `latent_augment.py`, `speech_to_text_finetune.py` and
`speech_to_text_finetune_cached.py` (the last being the training entry point). They are symlinks
into the live tree, not copies, so there is only ever one real file to edit. They started out as
genuine byte-identical copies and were converted once that was noticed.

## What is deliberately not in this repo

- **`perso/oli_spoken_dataset/`**, 205 clips of my own voice reading sentences containing drug names aloud. It was the
  only real (non-synthetic) in-domain signal in the whole setup and one of the six equally weighted
  checkpoint monitors, so it is still referenced in `training_config.yaml` to keep that an accurate
  record. It will not resolve on a fresh clone. See the note at those entries for how to run
  without it.
- **Audio files.** The `.wav` files behind `perso/nemo_dataset/` and `perso/drug_sentence_dataset/`
  are gitignored; only the manifests are here. Regenerate them with the TTS container linked above.
- **Measured benchmark results.** The scripts are here, the numbers are not.
- **The docker-stopping block** that the real `training_start.sh` used to free GPU memory before a
  run. It hardcoded paths on my machine.
- **Large dataset trees**, reached in the real setup through gitignored symlinks
  (`perso/*_ignore-backups`). Paths in the config are relative to those symlinks, so nothing
  machine-specific is committed.

## Credits and licence

Upstream NeMo is Apache-2.0 and remains so; see [LICENSE](LICENSE). The patches and the `perso/`
scripts in this fork are offered under the same licence.

Note that the [PARROT](https://doi.org/10.1016/j.ejrai.2025.100066) subset of the training corpus is CC BY-NC-SA and was used
**evaluation-only**, never for training.

Much of the work in this fork was done with AI coding agents, principally
[Claude Code](https://claude.com/claude-code) and, for a handful of commits, [aider](https://aider.chat).
The `Co-authored-by` trailers in the original unsquashed history recorded which model made which
change; that detail is lost in the squash, so it is stated here instead. The measurements,
diagnoses and design decisions were reviewed and run by me.

Thanks to [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock), which substantially improved my GPU performance.

---

*Upstream NeMo's own README is available in the
[upstream repository](https://github.com/NVIDIA-NeMo/NeMo/blob/main/README.md).*
