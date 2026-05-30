"""Stream multi-schema parquet shards into a single RWKV binidx (.bin/.idx).

Auto-detects schema per file (not per-run), so you can mix:
  - ShareGPT chat: column `conversations` / `messages` / `conversation`
                   (list of {from/role, value/content} dicts)
  - Plain text:    column `text` / `content` / `story` / `body`
                   (single string per row)

By default, includes ALL `*.parquet` files under --dataset_dir EXCEPT names
starting with `test` (test splits must never be in training data). Pass
--include_test to override, or --exclude to drop additional files.

Parallelism: tokenizes shards in parallel across N worker processes. The main
process receives shard results in submission order and writes binidx
sequentially, so output is byte-identical to a single-threaded run.

Usage:
    python tools/parquet_to_binidx.py
    python tools/parquet_to_binidx.py --workers 8
    python tools/parquet_to_binidx.py --workers 1            # disable parallelism
    python tools/parquet_to_binidx.py --limit_shards 2       # smoke test
"""

import argparse
import fnmatch
import glob
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
RWKV_V5 = REPO_ROOT / "RWKV-LM-main" / "RWKV-LM-main" / "RWKV-v5"
sys.path.insert(0, str(RWKV_V5))

from tokenizer.rwkv_tokenizer import TRIE_TOKENIZER  # noqa: E402
from src.binidx import MMapIndexedDataset  # noqa: E402

VOCAB_PATH = RWKV_V5 / "tokenizer" / "rwkv_vocab_v20230424.txt"
CONV_COL_CANDIDATES = ("conversations", "messages", "conversation")
TEXT_COL_CANDIDATES = ("text", "content", "story", "body")

# Per-worker tokenizer, loaded once via initializer (spawn re-imports module
# but the tokenizer is constructed in _worker_init, not at import time).
_TOKENIZER: TRIE_TOKENIZER | None = None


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


def render_sharegpt(turns) -> str:
    parts = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        speaker = turn.get("from") or turn.get("role") or "user"
        content = turn.get("value") or turn.get("content") or ""
        if not content:
            continue
        speaker = speaker.strip().lower()
        if speaker in ("human", "user"):
            label = "User"
        elif speaker in ("gpt", "assistant", "bot", "ai"):
            label = "Assistant"
        elif speaker == "system":
            label = "System"
        else:
            label = speaker.capitalize() or "User"
        parts.append(f"{label}: {content}\n\n")
    return "".join(parts)


def detect_schema(schema) -> tuple[str, str]:
    """Return (column_name, kind) where kind is 'sharegpt' or 'text'."""
    cols = list(schema.names)
    for c in CONV_COL_CANDIDATES:
        if c in cols:
            return c, "sharegpt"
    for c in TEXT_COL_CANDIDATES:
        if c in cols:
            return c, "text"
    raise RuntimeError(
        f"No conversation/text column found. Schema: {cols}. "
        f"Tried conv={CONV_COL_CANDIDATES} text={TEXT_COL_CANDIDATES}"
    )


def collect_shards(dataset_dir: str, exclude_patterns: list[str],
                   include_test: bool = False) -> list[str]:
    all_pq = sorted(glob.glob(os.path.join(dataset_dir, "*.parquet")))
    default_excludes = [] if include_test else ["test*.parquet"]
    excludes = default_excludes + (exclude_patterns or [])
    keep = []
    dropped = []
    for p in all_pq:
        name = os.path.basename(p)
        if any(fnmatch.fnmatch(name, pat) for pat in excludes):
            dropped.append(name)
            continue
        keep.append(p)
    if dropped:
        print(f"Excluded {len(dropped)} file(s): {dropped}")
    return keep


def _worker_init():
    global _TOKENIZER
    _TOKENIZER = TRIE_TOKENIZER(str(VOCAB_PATH))


def _worker_tokenize(shard_and_limit: tuple[str, int]) -> dict:
    """Tokenize one shard. Runs in a worker process. Returns a dict with
    docs (list of np.uint16 arrays), token/doc/skip counts, and the schema
    kind. On schema-detection failure, returns docs=[] with an error string."""
    global _TOKENIZER
    shard_path, row_limit = shard_and_limit
    try:
        pf = pq.ParquetFile(shard_path)
        text_col, col_kind = detect_schema(pf.schema_arrow)
    except Exception as e:
        return {
            'shard': os.path.basename(shard_path),
            'docs': [], 'tokens': 0, 'skipped': 0,
            'col_kind': None, 'error': f'schema: {e}',
        }

    docs: list[np.ndarray] = []
    n_skipped = 0
    n_tokens = 0
    rows_seen = 0
    for batch in pf.iter_batches(batch_size=2048, columns=[text_col]):
        col = batch.column(0).to_pylist()
        for raw in col:
            if row_limit and rows_seen >= row_limit:
                break
            rows_seen += 1
            if col_kind == "sharegpt":
                rendered = render_sharegpt(raw or [])
            else:
                rendered = (raw or "").strip() if isinstance(raw, str) else ""
            if not rendered:
                n_skipped += 1
                continue
            try:
                toks = _TOKENIZER.encode(rendered)
            except Exception:
                n_skipped += 1
                continue
            if not toks:
                n_skipped += 1
                continue
            toks.append(0)
            docs.append(np.array(toks, dtype=np.uint16))
            n_tokens += len(toks)
        if row_limit and rows_seen >= row_limit:
            break
    return {
        'shard': os.path.basename(shard_path),
        'docs': docs,
        'tokens': n_tokens,
        'skipped': n_skipped,
        'col_kind': col_kind,
        'error': None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", default=str(REPO_ROOT / "dataset"))
    ap.add_argument("--out", default=str(REPO_ROOT / "dataset" / "train"))
    ap.add_argument("--ctx_len", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=0,
                    help="Tokenizer worker processes. 0 = auto (cpu_count - 2, max 8). "
                         "1 disables parallelism (useful for debugging).")
    ap.add_argument("--limit_shards", type=int, default=0,
                    help="Process only first N shards (0 = all). Use for smoke tests.")
    ap.add_argument("--limit_rows_per_shard", type=int, default=0,
                    help="Process only first N rows of each shard (0 = all).")
    ap.add_argument("--exclude", action="append", default=[],
                    help="Glob pattern(s) of parquet filenames to skip. "
                         "Repeatable: --exclude holdout.parquet --exclude foo*.parquet")
    ap.add_argument("--include_test", action="store_true",
                    help="Include test*.parquet files in training. NOT RECOMMENDED — "
                         "you lose held-out eval signal and contaminate Phase 3 RFT.")
    args = ap.parse_args()

    shards = collect_shards(args.dataset_dir, args.exclude, args.include_test)
    if not shards:
        raise SystemExit(f"No parquet shards (after excludes) under {args.dataset_dir}")
    if args.limit_shards > 0:
        shards = shards[: args.limit_shards]
    print(f"Will process {len(shards)} parquet shard(s)")

    if args.workers > 0:
        n_workers = args.workers
    else:
        n_workers = min(8, max(1, (os.cpu_count() or 2) - 2))
    n_workers = min(n_workers, len(shards))
    print(f"Using {n_workers} tokenizer worker(s)")

    bin_path = args.out + ".bin"
    idx_path = args.out + ".idx"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    builder = MMapIndexedDatasetBuilder(bin_path, dtype=np.uint16)

    n_docs = 0
    n_tokens = 0
    n_skipped = 0
    schemas_seen: dict[str, int] = {}
    shard_inputs = [(s, args.limit_rows_per_shard) for s in shards]

    pbar = tqdm(total=len(shards), desc="shards", unit="file")
    if n_workers == 1:
        # Inline path — useful for debugging worker errors.
        _worker_init()
        results_iter = (_worker_tokenize(x) for x in shard_inputs)
    else:
        ctx = mp.get_context("spawn")
        pool = ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init,
                                   mp_context=ctx)
        results_iter = pool.map(_worker_tokenize, shard_inputs, chunksize=1)

    try:
        for result in results_iter:
            pbar.update(1)
            if result['error']:
                tqdm.write(f"  SKIP {result['shard']}: {result['error']}")
                continue
            for arr in result['docs']:
                builder.add_item(arr)
                builder.end_document()
                n_docs += 1
            n_tokens += result['tokens']
            n_skipped += result['skipped']
            key = result['col_kind'] or "unknown"
            schemas_seen[key] = schemas_seen.get(key, 0) + 1
            pbar.set_postfix(tot=f"{n_tokens/1e9:.2f}B", docs=f"{n_docs:,}")
            tqdm.write(f"  {result['shard']}: {result['tokens']:,} tok "
                       f"({result['col_kind']}) [total: {n_tokens:,}]")
    finally:
        pbar.close()
        if n_workers > 1:
            pool.shutdown(wait=True)

    builder.finalize(idx_path)
    print(f"\nSchemas seen: {schemas_seen}")
    print(f"Wrote {bin_path} ({os.path.getsize(bin_path) / 1e9:.2f} GB)")
    print(f"Wrote {idx_path}")
    print(f"Total docs: {n_docs:,}, total tokens: {n_tokens:,}, skipped: {n_skipped:,}")

    args_out = Path(args.dataset_dir) / "training_args.txt"
    if n_tokens >= args.ctx_len * 3:
        n_chunk = (n_tokens // args.ctx_len) - 1
        for i in range(n_chunk, 0, -1):
            if i % 3 == 2 and is_prime(i):
                print(f"\nmagic_prime = {i} (for ctx_len {args.ctx_len})")
                line = f"--my_exit_tokens {n_tokens} --magic_prime {i} --ctx_len {args.ctx_len}"
                print(f"\nTraining args:\n  {line}\n")
                args_out.write_text(line + "\n", encoding="utf-8")
                print(f"Wrote {args_out}")
                return
    print("(dataset too small to compute magic_prime)")
    args_out.write_text(f"--ctx_len {args.ctx_len}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
