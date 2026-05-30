"""Phase 3 RFT step 1: extract prompts from the test split.

Reads dataset/test-00000-of-00001.parquet (held-out ShareGPT rows). For each
row, takes the system + first human turn as the "prompt" and the first gpt
turn as a "reference" (used by score_candidates.py for style similarity).

Output: phase3_rft/prompts.jsonl — one JSON object per line:
    {"id": int, "prompt": str, "reference": str}

Usage:
    python tools/rft/extract_prompts.py
    python tools/rft/extract_prompts.py --limit 100   # smoke test
"""

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_IN = REPO_ROOT / "dataset" / "test-00000-of-00001.parquet"
DEFAULT_OUT = REPO_ROOT / "phase3_rft" / "prompts.jsonl"


def render_prefix(turns) -> tuple[str, str]:
    """Return (prompt, reference). Prompt = system + first human, formatted in
    RWKV training-time chat format. Reference = first gpt response (raw)."""
    sys_text = ""
    human_text = ""
    gpt_text = ""
    for turn in turns or []:
        if not isinstance(turn, dict):
            continue
        speaker = (turn.get("from") or turn.get("role") or "").strip().lower()
        content = turn.get("value") or turn.get("content") or ""
        if not content:
            continue
        if speaker == "system" and not sys_text:
            sys_text = content
        elif speaker in ("human", "user") and not human_text:
            human_text = content
        elif speaker in ("gpt", "assistant", "bot", "ai") and not gpt_text:
            gpt_text = content
            break  # we have what we need
    if not human_text:
        return "", ""
    parts = []
    if sys_text:
        parts.append(f"System: {sys_text}\n\n")
    parts.append(f"User: {human_text}\n\nAssistant:")
    return "".join(parts), gpt_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_parquet", default=str(DEFAULT_IN),
                    help="Test-split parquet with `conversations` column")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0,
                    help="Stop after N valid rows (0 = all). Use for smoke tests.")
    args = ap.parse_args()

    in_path = Path(args.in_parquet)
    if not in_path.is_file():
        sys.exit(f"Test parquet not found: {in_path}")

    pf = pq.ParquetFile(str(in_path))
    cols = list(pf.schema_arrow.names)
    if "conversations" not in cols:
        sys.exit(f"Expected `conversations` column, got: {cols}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_kept = 0
    n_skipped = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for batch in pf.iter_batches(batch_size=1024, columns=["conversations"]):
            for turns in batch.column(0).to_pylist():
                if args.limit and n_kept >= args.limit:
                    break
                prompt, ref = render_prefix(turns)
                if not prompt:
                    n_skipped += 1
                    continue
                f.write(json.dumps({"id": n_kept, "prompt": prompt,
                                    "reference": ref}, ensure_ascii=False))
                f.write("\n")
                n_kept += 1
            if args.limit and n_kept >= args.limit:
                break

    print(f"Wrote {n_kept:,} prompts to {out_path}")
    print(f"Skipped {n_skipped:,} (missing human turn)")
    print(f"Avg prompt len: read with `wc -l` to confirm")


if __name__ == "__main__":
    main()
