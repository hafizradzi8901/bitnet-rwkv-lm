"""Smoke test for RNN-mode inference. Loads the latest checkpoint, generates
some tokens, prints throughput. Compare against the ~1 tok/s GPT-mode baseline.

Usage:
    python tools/phase5/test_rnn.py
    python tools/phase5/test_rnn.py --tokens 100 --prompt "User: tell me a story.\\n\\nAssistant:"
"""

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import toolchain  # noqa: E402
toolchain.setup(verbose=False)

import torch  # noqa: E402

from tools.phase5.rnn_inference import RWKVRunner  # noqa: E402

DEFAULT_CKPT_DIR = REPO_ROOT / "out" / "bitnet-rwkv7-150m"


def latest_checkpoint(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.is_dir():
        return None
    cands = []
    for p in ckpt_dir.glob("rwkv-*.pth"):
        try:
            cands.append((int(p.stem.split("-")[1]), p))
        except (IndexError, ValueError):
            continue
    if not cands:
        return None
    cands.sort()
    return cands[-1][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="Path to .pth (default: latest)")
    ap.add_argument("--prompt", default="User: Write a short story about a cat.\n\nAssistant:")
    ap.add_argument("--tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--rep_penalty", type=float, default=1.15)
    args = ap.parse_args()

    ckpt = Path(args.ckpt) if args.ckpt else latest_checkpoint(DEFAULT_CKPT_DIR)
    if ckpt is None or not ckpt.is_file():
        sys.exit(f"No checkpoint found in {DEFAULT_CKPT_DIR}")
    print(f"[ckpt] {ckpt}")

    print(f"[load] initializing runner...")
    t0 = time.time()
    runner = RWKVRunner(ckpt)
    print(f"[load] done in {time.time()-t0:.1f}s")

    print(f"\n[prompt] {args.prompt!r}")
    print(f"[generation] ", end="", flush=True)

    t_first = None
    t_start = time.time()
    n_emit = 0
    for tok, piece in runner.generate(
            args.prompt, max_tokens=args.tokens,
            temperature=args.temperature, top_p=args.top_p,
            rep_penalty=args.rep_penalty):
        if t_first is None:
            t_first = time.time()
        print(piece, end="", flush=True)
        n_emit += 1

    t_end = time.time()
    print()  # newline
    print(f"\n[stats]")
    print(f"  prefill + 1st token: {t_first - t_start:.2f}s")
    print(f"  generated tokens:    {n_emit}")
    if n_emit > 0 and t_first is not None:
        gen_time = t_end - t_first
        print(f"  generation time:     {gen_time:.2f}s")
        print(f"  steady-state speed:  {n_emit / gen_time:.1f} tok/s")
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
