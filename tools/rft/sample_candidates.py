"""Phase 3 RFT step 2: generate N candidate continuations per prompt.

Uses Phase 5a RNN-mode inference (~30 tok/s on 0.15B vs ~1 tok/s GPT-mode).
For each prompt in phase3_rft/prompts.jsonl, generate --n_samples
continuations and write to phase3_rft/candidates.jsonl.

Output JSONL — one row per prompt:
    {"id": int, "prompt": str, "reference": str, "samples": [str, ...]}

Resume-safe: re-running skips prompt IDs already in the output file.

Usage:
    # smoke test (10 prompts, 2 samples, ~3 min on 0.15B in RNN-mode):
    python tools/rft/sample_candidates.py --limit_prompts 10 --n_samples 2 --max_tokens 100

    # 200-prompt subset for first RFT pass (~7 hours in RNN-mode):
    python tools/rft/sample_candidates.py --limit_prompts 200 --n_samples 4 --max_tokens 250

    # full run (slow but real):
    python tools/rft/sample_candidates.py --n_samples 8 --max_tokens 300

Time math at 30 tok/s in RNN-mode:
    16k prompts × 8 samples × 300 tok / 30 tok/s = ~360 hours = 50 sleep nights
    Subset to 500 prompts: ~12 hours = 2 sleep nights
    Subset to 200 prompts: ~5 hours = 1 sleep night
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import toolchain  # noqa: E402
toolchain.setup(verbose=False)

from tqdm import tqdm  # noqa: E402

from tools.phase5.rnn_inference import RWKVRunner  # noqa: E402

DEFAULT_CKPT_DIR = REPO_ROOT / "out" / "bitnet-rwkv7-150m"
DEFAULT_PROMPTS = REPO_ROOT / "phase3_rft" / "prompts.jsonl"
DEFAULT_OUT = REPO_ROOT / "phase3_rft" / "candidates.jsonl"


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


def load_done_ids(out_path: Path) -> set[int]:
    done: set[int] = set()
    if not out_path.is_file():
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--ckpt", default=None,
                    help="Path to .pth (default: latest in out/bitnet-rwkv7-150m/)")
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top_p", type=float, default=0.92)
    ap.add_argument("--rep_penalty", type=float, default=1.15)
    ap.add_argument("--rep_window", type=int, default=64)
    ap.add_argument("--limit_prompts", type=int, default=0,
                    help="Stop after N prompts (0 = all). Use for smoke tests.")
    args = ap.parse_args()

    ckpt = Path(args.ckpt) if args.ckpt else latest_checkpoint(DEFAULT_CKPT_DIR)
    if ckpt is None or not ckpt.is_file():
        sys.exit("No checkpoint found. Use --ckpt or train first.")
    print(f"[ckpt] {ckpt}")

    prompts_path = Path(args.prompts)
    if not prompts_path.is_file():
        sys.exit(f"Prompts not found: {prompts_path}\n"
                 f"Run: python tools/rft/extract_prompts.py")

    prompts = []
    with open(prompts_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    if args.limit_prompts > 0:
        prompts = prompts[: args.limit_prompts]
    print(f"[prompts] {len(prompts)} loaded")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = load_done_ids(out_path)
    todo = [p for p in prompts if p["id"] not in done_ids]
    print(f"[resume] {len(done_ids)} already done, {len(todo)} to generate")
    if not todo:
        print("Nothing to do.")
        return

    print(f"[load] initializing RNN runner...")
    runner = RWKVRunner(str(ckpt))
    print(f"[load] ready")

    with open(out_path, "a", encoding="utf-8") as f_out:
        bar = tqdm(todo, desc="prompts", unit="prompt")
        total_tokens = 0
        t_run0 = time.time()
        for entry in bar:
            samples = []
            t_prompt = time.time()
            for k in range(args.n_samples):
                pieces = []
                for _, piece in runner.generate(
                        entry["prompt"],
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        rep_penalty=args.rep_penalty,
                        rep_window=args.rep_window):
                    pieces.append(piece)
                sample_text = "".join(pieces).strip()
                samples.append(sample_text)
                total_tokens += len(pieces)
                elapsed = time.time() - t_run0
                bar.set_postfix(s=f"{k+1}/{args.n_samples}",
                                tok_s=f"{total_tokens/elapsed:.1f}",
                                pt=f"{time.time()-t_prompt:.0f}s")
            row = {"id": entry["id"], "prompt": entry["prompt"],
                   "reference": entry.get("reference", ""), "samples": samples}
            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            f_out.flush()
    print(f"\n[done] wrote to {out_path}")


if __name__ == "__main__":
    main()
