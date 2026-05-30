"""Phase 3 RFT step 4: build the binidx dataset for fine-tuning.

For each scored prompt, keep the top-K winners. Format each kept sample as
ShareGPT-style chat ("System: ... User: ... Assistant: <winner>") and tokenize
into a binidx file the launcher can train against.

Output: dataset/rft.bin / .idx + dataset/rft_args.txt (analogous to
training_args.txt but with a smaller my_exit_tokens for the shorter run).

Usage:
    python tools/rft/build_rft_dataset.py
    python tools/rft/build_rft_dataset.py --top_k 1   # only the best per prompt
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RWKV_V5 = REPO_ROOT / "RWKV-LM-main" / "RWKV-LM-main" / "RWKV-v5"
sys.path.insert(0, str(RWKV_V5))
sys.path.insert(0, str(REPO_ROOT))

from tokenizer.rwkv_tokenizer import TRIE_TOKENIZER  # noqa: E402
from src.binidx import MMapIndexedDataset  # noqa: E402

VOCAB_PATH = RWKV_V5 / "tokenizer" / "rwkv_vocab_v20230424.txt"
DEFAULT_SCORED = REPO_ROOT / "phase3_rft" / "scored.jsonl"
DEFAULT_OUT = REPO_ROOT / "dataset" / "rft"


class MMapIndexedDatasetBuilder:
    def __init__(self, out_file, dtype=np.uint16):
        self._data_file = open(out_file, "wb")
        self._dtype = dtype
        self._sizes = []
        self._doc_idx = [0]

    def add_item(self, np_array):
        assert np_array.dtype == self._dtype
        self._data_file.write(np_array.tobytes(order="C"))
        self._sizes.append(np_array.size)

    def end_document(self):
        self._doc_idx.append(len(self._sizes))

    def finalize(self, index_file):
        self._data_file.close()
        with MMapIndexedDataset.Index.writer(index_file, self._dtype) as index:
            index.write(self._sizes, self._doc_idx)


def is_prime(n: int) -> bool:
    if n <= 1:
        return False
    if n <= 3:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default=str(DEFAULT_SCORED))
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="Output prefix; writes <out>.bin / <out>.idx / dataset/rft_args.txt")
    ap.add_argument("--top_k", type=int, default=2,
                    help="How many top-scoring samples to keep per prompt (default 2)")
    ap.add_argument("--ctx_len", type=int, default=1024)
    ap.add_argument("--min_score", type=float, default=None,
                    help="Skip prompts whose best sample has total score < min_score")
    args = ap.parse_args()

    scored_path = Path(args.scored)
    if not scored_path.is_file():
        sys.exit(f"Scored file not found: {scored_path}")

    tokenizer = TRIE_TOKENIZER(str(VOCAB_PATH))
    bin_path = args.out + ".bin"
    idx_path = args.out + ".idx"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    builder = MMapIndexedDatasetBuilder(bin_path, dtype=np.uint16)

    n_docs = 0
    n_tokens = 0
    n_skipped = 0
    n_prompts = 0
    with open(scored_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n_prompts += 1
            samples = row.get("samples", [])
            scores = row.get("scores", [])
            if not samples or not scores:
                n_skipped += 1
                continue
            ranked = sorted(range(len(samples)),
                            key=lambda i: scores[i]["total"], reverse=True)
            top = ranked[: max(1, args.top_k)]
            if args.min_score is not None:
                top = [i for i in top if scores[i]["total"] >= args.min_score]
            if not top:
                n_skipped += 1
                continue
            for i in top:
                # row['prompt'] already ends with "Assistant:" (from extract_prompts).
                # Stitch on the winning sample as the assistant turn, then "\n\n".
                full_doc = row["prompt"] + " " + samples[i].strip() + "\n\n"
                toks = tokenizer.encode(full_doc)
                if not toks:
                    continue
                toks.append(0)  # doc separator
                builder.add_item(np.array(toks, dtype=np.uint16))
                builder.end_document()
                n_docs += 1
                n_tokens += len(toks)

    builder.finalize(idx_path)
    print(f"Read {n_prompts:,} scored prompts; skipped {n_skipped:,}")
    print(f"Wrote {n_docs:,} docs, {n_tokens:,} tokens")
    print(f"  {bin_path} ({os.path.getsize(bin_path) / 1e6:.1f} MB)")
    print(f"  {idx_path}")

    args_out = REPO_ROOT / "dataset" / "rft_args.txt"
    if n_tokens >= args.ctx_len * 3:
        n_chunk = (n_tokens // args.ctx_len) - 1
        for i in range(n_chunk, 0, -1):
            if i % 3 == 2 and is_prime(i):
                line = (f"--my_exit_tokens {n_tokens} "
                        f"--magic_prime {i} --ctx_len {args.ctx_len}")
                args_out.write_text(line + "\n", encoding="utf-8")
                print(f"\nWrote {args_out}:\n  {line}")
                return
    args_out.write_text(f"--ctx_len {args.ctx_len}\n", encoding="utf-8")
    print("(dataset too small for magic_prime; you'll need a longer corpus)")


if __name__ == "__main__":
    main()
