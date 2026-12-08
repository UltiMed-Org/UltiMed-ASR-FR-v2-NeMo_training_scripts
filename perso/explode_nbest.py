"""Split a ``transcribe_augmented.py`` output into one ``{"audio", "hyp"}`` file per beam rank.

The regex mining (UltiMed-ASR-FR-v2-regex-fixes ``07_build_dataset_rules.sh``) reads one hypothesis per
clip, so rank k of every clip goes to ``<prefix>.r<k>.hyp.jsonl``. A clip whose n-best list is shorter
than k+1 is left out of that file (01 only mines the clips it has a hypothesis for); so is a hypothesis
holding ``<unk>`` (SentencePiece decodes it as " ⁇ "), which the shipped decoders ban.

Example: ``{"audio": "a.flac", "nbest": [["un", -1.0], ["hun", -3.2]]}`` writes ``{"audio": "a.flac",
"hyp": "un"}`` to ``<prefix>.r0.hyp.jsonl`` and ``{"audio": "a.flac", "hyp": "hun"}`` to ``.r1``.

    python perso/explode_nbest.py <nbest.jsonl> <prefix> [--ranks 3]

This file was written by Claude Code.
"""
import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("nbest")
    p.add_argument("prefix")
    p.add_argument("--ranks", type=int, default=3, help="ranks to write (0..N-1); deeper ones are dropped")
    a = p.parse_args()
    outs = [open(f"{a.prefix}.r{k}.hyp.jsonl", "w") for k in range(a.ranks)]
    counts = [0] * a.ranks
    for line in open(a.nbest):
        r = json.loads(line)
        for k, (text, _score) in enumerate(r["nbest"][: a.ranks]):
            if "⁇" in text or "<unk>" in text:
                continue
            outs[k].write(json.dumps({"audio": r["audio"], "hyp": text}, ensure_ascii=False) + "\n")
            counts[k] += 1
    for f in outs:
        f.close()
    print(f"{a.nbest}: clips per rank {counts}")


if __name__ == "__main__":
    main()
