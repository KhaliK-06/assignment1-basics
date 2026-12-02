#!/usr/bin/env python3
"""
CLI driver for training a byte-level BPE tokenizer.

It only imports BPE_Trainer from your existing train_bpe.py and calls it.
All hyperparameters / paths come from the command line.

Usage
-----
python run_bpe_train.py <input_path> \
    --vocab-size 10000 \
    --special-tokens '<|endoftext|>' \
    --num-processes 8 \
    --output-prefix bpe_tinystories \
    [--profile]

Examples
--------
# TinyStories
# TinyStories
uv run python cs336_basics/Tokenizer/trainer.py data/TinyStoriesV2-GPT4-train.txt \
    --vocab-size 10000 \
    --special-tokens '<|endoftext|>' \
    --num-processes 8 \
    --output-prefix bpe_tinystories \
    --profile

# OpenWebText + profile
uv run python cs336_basics/Tokenizer/trainer.py data/owt_train.txt \
    --vocab-size 32000 \
    --special-tokens '<|endoftext|>' \
    --num-processes 16 \
    --output-prefix bpe_owt \
    --profile
"""

import argparse
import os
import pickle
import sys
import time

# ---- import your trainer (no re-implementation here) ----
from cs336_basics.Tokenizer.train_bpe import BPE_Trainer


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def save_bpe(vocab, merges, prefix: str) -> None:
    """Persist vocab + merges next to <prefix>."""
    with open(f"{prefix}.vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open(f"{prefix}.merges.pkl", "wb") as f:
        pickle.dump(merges, f)


def peak_rss_gb() -> float:
    """Best-effort peak RSS in GB (Linux: KiB, macOS: bytes)."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / 1e9 if sys.platform == "darwin" else rss / 1e6
    except Exception:
        return float("nan")


def human_bytes(b: bytes) -> str:
    """Pretty-print a bytes token, truncating long ones."""
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        s = b.hex()
    if len(s) > 40:
        s = s[:40] + "…"
    return repr(s)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="CLI driver for training a byte-level BPE tokenizer."
    )
    ap.add_argument("input_path", type=str,
                    help="Path to the training corpus (UTF-8 text).")
    ap.add_argument("--vocab-size", type=int, required=True,
                    help="Maximum final vocabulary size (>= 256 + |special_tokens|).")
    ap.add_argument("--special-tokens", nargs="+", default=[],
                    help="Special tokens, e.g. '<|endoftext|>'.")
    ap.add_argument("--num-processes", type=int, default=4,
                    help="Worker processes for pre-tokenization.")
    ap.add_argument("--output-prefix", type=str, default=None,
                    help="Save vocab/merges to <prefix>.vocab.pkl / <prefix>.merges.pkl.")
    ap.add_argument("--profile", action="store_true",
                    help="Wrap training with cProfile, dump to <prefix>.prof.")
    ap.add_argument("--no-save", action="store_true",
                    help="Skip saving the trained tokenizer.")
    args = ap.parse_args()

    # ---- optional cProfile wrapper ----
    pr = None
    if args.profile:
        import cProfile
        pr = cProfile.Profile()
        pr.enable()

    # ---- train ----
    t0 = time.perf_counter()
    trainer = BPE_Trainer(
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens,
    )
    vocab, merges = trainer.train_bpe(
        args.input_path,
        num_processes=args.num_processes,
    )
    elapsed = time.perf_counter() - t0

    if pr is not None:
        pr.disable()
        prof_path = f"{args.output_prefix or 'bpe'}.prof"
        pr.dump_stats(prof_path)

    # ---- report ----
    longest = max(vocab.values(), key=len)
    print("=" * 60)
    print(f"input_path         : {args.input_path}")
    print(f"vocab size         : {len(vocab)} (requested {args.vocab_size})")
    print(f"# merges           : {len(merges)}")
    print(f"# special tokens   : {len(args.special_tokens)} -> {args.special_tokens}")
    print(f"training time      : {elapsed:.2f} s")
    print(f"peak RSS           : {peak_rss_gb():.2f} GB")
    print(f"longest token      : {human_bytes(longest)} "
          f"(len={len(longest)} bytes, id={_id_of(vocab, longest)})")
    print("=" * 60)

    if pr is not None:
        print(f"cProfile stats     : {prof_path}")

    # ---- save ----
    if args.output_prefix and not args.no_save:
        save_bpe(vocab, merges, args.output_prefix)
        print(f"saved vocab        : {args.output_prefix}.vocab.pkl")
        print(f"saved merges       : {args.output_prefix}.merges.pkl")


def _id_of(vocab, token: bytes) -> int:
    for k, v in vocab.items():
        if v == token:
            return k
    return -1


if __name__ == "__main__":
    main()