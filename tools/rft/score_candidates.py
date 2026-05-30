"""Phase 3 RFT step 3: score each (prompt, sample) pair.

Heuristic scoring (sum, higher = better):
  a) Length: in target range [args.target_min, args.target_max] -> +1, else 0
  b) Repetition: -10 * fraction of trigrams that appear more than once
  c) Style similarity (optional): cosine similarity to reference style snippets
     using sentence-transformers (all-MiniLM-L6-v2 by default). Skipped if
     phase3_rft/reference_style_snippets.txt is absent or sentence-transformers
     not installed.
  d) Self-perplexity bonus: -log(ppl) / 10. Lower ppl = the model finds the
     sample plausible -> we trust it more. (Only applied if --score_ppl.)

Output: phase3_rft/scored.jsonl with the same shape as candidates.jsonl plus
        a "scores" list (parallel to "samples") and a "best_idx" winner pick.

Usage:
    python tools/rft/score_candidates.py
    python tools/rft/score_candidates.py --score_ppl --ckpt path/to/.pth
"""

import argparse
import json
import os
import re
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RWKV_V5 = REPO_ROOT / "RWKV-LM-main" / "RWKV-LM-main" / "RWKV-v5"
sys.path.insert(0, str(RWKV_V5))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

DEFAULT_CANDIDATES = REPO_ROOT / "phase3_rft" / "candidates.jsonl"
DEFAULT_OUT = REPO_ROOT / "phase3_rft" / "scored.jsonl"
DEFAULT_REF_SNIPPETS = REPO_ROOT / "phase3_rft" / "reference_style_snippets.txt"
DEFAULT_CKPT_DIR = REPO_ROOT / "out" / "bitnet-rwkv7-150m"


def repetition_score(text: str) -> float:
    """Fraction of trigrams that appear more than once. Returns 1.0 (= "fully
    repetitive, bad") when the text is too short to evaluate, so degenerate
    one-word outputs don't beat real prose by sneaking past the rep penalty."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < 4:
        return 1.0
    trigrams = list(zip(words, words[1:], words[2:]))
    if not trigrams:
        return 1.0
    counts: dict[tuple, int] = {}
    for tg in trigrams:
        counts[tg] = counts.get(tg, 0) + 1
    repeats = sum(1 for c in counts.values() if c > 1)
    return repeats / len(counts)


def length_score(text: str, lo: int, hi: int) -> float:
    """Continuous length scoring: punishes too-short and too-long, peaks
    in [lo, hi]. Empty/near-empty outputs get the strongest penalty so they
    can't win on a technicality."""
    n = len(text.split())
    if n == 0:
        return -5.0
    if n < lo // 4:
        return -3.0
    if n < lo:
        return -1.0
    if n > hi * 2:
        return -2.0
    if n > hi:
        return -0.5
    return 1.0


def load_reference_snippets(path: Path) -> list[str]:
    """Reference snippets file: snippets separated by blank lines."""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    snips = [s.strip() for s in re.split(r"\n\s*\n", text) if s.strip()]
    return snips


def get_style_scorer(ref_snippets: list[str]):
    """Return a callable (text) -> float (cosine sim to closest reference).
    Returns no-op (lambda _: 0.0) if sentence-transformers not installed or
    no reference snippets."""
    if not ref_snippets:
        print("[style] no reference snippets — skipping style similarity")
        return lambda _: 0.0
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
    except ImportError:
        print("[style] sentence-transformers not installed — skipping. "
              "Install with: pip install sentence-transformers")
        return lambda _: 0.0

    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    print(f"[style] loaded encoder, embedding {len(ref_snippets)} reference snippets")
    ref_emb = model.encode(ref_snippets, convert_to_numpy=True, normalize_embeddings=True)

    def score(text: str) -> float:
        if not text.strip():
            return 0.0
        emb = model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
        sims = ref_emb @ emb  # cosine since both normalized
        return float(sims.max())
    return score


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


def make_args_from_state(state):
    n_embd = state["emb.weight"].shape[1]
    n_layer = 0
    while f"blocks.{n_layer}.ln1.weight" in state:
        n_layer += 1
    a = types.SimpleNamespace()
    a.n_layer = n_layer
    a.n_embd = n_embd
    a.dim_att = state["blocks.0.att.receptance.weight"].shape[0]
    a.dim_ffn = state["blocks.0.ffn.key.weight"].shape[0]
    a.ctx_len = 2048
    a.vocab_size = state["emb.weight"].shape[0]
    a.head_size_a = 64
    a.head_size_divisor = 8
    a.bitnet = 1
    a.dropout = 0.0
    a.head_qk = 0
    a.tiny_att_dim = 0
    a.tiny_att_layer = -999
    a.pre_ffn = 0
    a.my_pos_emb = 0
    a.my_testing = "x070"
    a.train_type = ""
    a.grad_cp = 0
    a.layerwise_lr = 1
    a.weight_decay = 0
    a.lr_init = 0
    a.lr_final = 0
    a.beta1 = 0.9
    a.beta2 = 0.99
    a.adam_eps = 1e-18
    a.warmup_steps = 0
    a.betas = (a.beta1, a.beta2)
    a.real_bsz = 1
    return a


def get_ppl_scorer(ckpt_path: Path):
    """Return (text) -> log(ppl). Loads RWKV model, computes mean cross-entropy
    on each input. Slow — only call if --score_ppl."""
    os.environ.setdefault("RWKV_JIT_ON", "0")
    os.environ.setdefault("RWKV_FLOAT_MODE", "bf16")
    os.environ["RWKV_MY_TESTING"] = "x070"
    os.environ["RWKV_HEAD_SIZE_A"] = "64"
    os.environ["RWKV_TRAIN_TYPE"] = ""

    import toolchain
    toolchain.setup(verbose=False)
    import torch
    import torch.nn.functional as F
    from src.model import RWKV
    from tokenizer.rwkv_tokenizer import TRIE_TOKENIZER

    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    rwkv_args = make_args_from_state(state)
    model = RWKV(rwkv_args)
    model.load_state_dict(state)
    model = model.to("cuda", dtype=torch.bfloat16).eval()
    tokenizer = TRIE_TOKENIZER(str(REPO_ROOT / "RWKV-LM-main" / "RWKV-LM-main" /
                                   "RWKV-v5" / "tokenizer" / "rwkv_vocab_v20230424.txt"))
    print(f"[ppl] loaded model from {ckpt_path}")

    CHUNK_LEN = 16

    def score(text: str) -> float:
        ids = tokenizer.encode(text)
        if len(ids) < 2:
            return 0.0
        # pad to chunk multiple
        pad = (-len(ids)) % CHUNK_LEN
        ids_p = [0] * pad + ids
        x = torch.tensor([ids_p], device="cuda", dtype=torch.long)
        with torch.no_grad():
            logits = model(x)
        # cross-entropy on the unpadded portion only
        log_probs = F.log_softmax(logits[0].float(), dim=-1)
        targets = torch.tensor(ids_p[1:] + [0], device="cuda")
        token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        token_lp = token_lp[pad:pad + len(ids) - 1]  # mask off padding
        nll = -token_lp.mean().item()
        return nll  # = log(ppl)

    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(DEFAULT_CANDIDATES))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--ref_snippets", default=str(DEFAULT_REF_SNIPPETS))
    ap.add_argument("--target_min", type=int, default=80,
                    help="Min word count for full length score (default 80)")
    ap.add_argument("--target_max", type=int, default=400,
                    help="Max word count for full length score (default 400)")
    ap.add_argument("--score_ppl", action="store_true",
                    help="Also score self-perplexity (loads RWKV, slow).")
    ap.add_argument("--ckpt", default=None,
                    help="Checkpoint for ppl scoring (default: latest)")
    args = ap.parse_args()

    cand_path = Path(args.candidates)
    if not cand_path.is_file():
        sys.exit(f"Candidates not found: {cand_path}")

    style_score = get_style_scorer(load_reference_snippets(Path(args.ref_snippets)))
    ppl_score = None
    if args.score_ppl:
        ckpt = Path(args.ckpt) if args.ckpt else latest_checkpoint(DEFAULT_CKPT_DIR)
        if ckpt is None:
            sys.exit("No checkpoint found for ppl scoring.")
        ppl_score = get_ppl_scorer(ckpt)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(cand_path, "r", encoding="utf-8") as f_in, \
         open(out_path, "w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            scores = []
            for sample in row["samples"]:
                a = length_score(sample, args.target_min, args.target_max)
                b = -10.0 * repetition_score(sample)
                c = style_score(sample)
                d = (-ppl_score(sample) / 10.0) if ppl_score else 0.0
                scores.append({"length": a, "rep": b, "style": c, "ppl": d,
                               "total": a + b + c + d})
            best_idx = max(range(len(scores)), key=lambda i: scores[i]["total"])
            row["scores"] = scores
            row["best_idx"] = best_idx
            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_rows += 1
    print(f"Scored {n_rows} prompts -> {out_path}")


if __name__ == "__main__":
    main()
