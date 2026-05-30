"""Quick inference for BitNet-RWKV-7 checkpoints.

Loads a trained .pth, encodes a prompt with the RWKV World tokenizer, and
generates continuation tokens via greedy or temperature sampling.

Usage:
    python tools/infer.py --prompt "User: Tell me a story.\\n\\nAssistant:"
    python tools/infer.py --ckpt out/bitnet-rwkv7-150m/rwkv-5.pth --tokens 100 --temp 0.8

Notes:
    - GPT-mode (no RNN state caching). Re-runs full forward each token. Fine
      for short generations; slow for long ones. ~50 tokens completes in 30-60 s
      on RTX 5060 for 0.15B model.
    - At < 5 mini-epochs of training the output is gibberish-with-real-words.
      That's expected for from-scratch training; not a bug.
"""

import argparse
import os
import sys
import types
from pathlib import Path

# Windows cp1252 console can't encode replacement chars; force utf-8 + replace.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parent.parent
RWKV_V5 = REPO_ROOT / "RWKV-LM-main" / "RWKV-LM-main" / "RWKV-v5"
sys.path.insert(0, str(RWKV_V5))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import toolchain
toolchain.setup(verbose=True)

# JIT must be off (BitLinear is incompatible with TorchScript)
os.environ.setdefault("RWKV_JIT_ON", "0")
os.environ.setdefault("RWKV_FLOAT_MODE", "bf16")
os.environ["RWKV_MY_TESTING"] = "x070"
os.environ["RWKV_HEAD_SIZE_A"] = "64"
os.environ["RWKV_TRAIN_TYPE"] = ""

import torch
import torch.nn.functional as F


def make_args(ckpt_state, ctx_len=1024):
    n_embd = ckpt_state["emb.weight"].shape[1]
    n_layer = 0
    while f"blocks.{n_layer}.ln1.weight" in ckpt_state:
        n_layer += 1
    a = types.SimpleNamespace()
    a.n_layer = n_layer
    a.n_embd = n_embd
    a.dim_att = n_embd
    a.dim_ffn = 4 * n_embd
    a.ctx_len = ctx_len
    a.vocab_size = ckpt_state["emb.weight"].shape[0]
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


def sample_logits(logits, temperature, top_p):
    if temperature <= 0:
        return int(logits.argmax(-1))
    probs = F.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cum = sorted_p.cumsum(-1)
        cutoff = (cum > top_p).float().argmax()
        sorted_p[cutoff + 1:] = 0
        sorted_p = sorted_p / sorted_p.sum()
        choice = torch.multinomial(sorted_p, 1)
        return int(sorted_idx[choice])
    return int(torch.multinomial(probs, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None,
                    help="Path to rwkv-{N}.pth. Defaults to latest in out/bitnet-rwkv7-150m/")
    ap.add_argument("--prompt", default="User: Tell me a story about a curious cat.\n\nAssistant:")
    ap.add_argument("--tokens", type=int, default=80, help="Tokens to generate")
    ap.add_argument("--temp", type=float, default=0.8, help="Sampling temperature; 0 = greedy")
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()

    if args.ckpt is None:
        ckpt_dir = REPO_ROOT / "out" / "bitnet-rwkv7-150m"
        cands = sorted(ckpt_dir.glob("rwkv-*.pth"),
                       key=lambda p: int(p.stem.split("-")[1]) if p.stem.split("-")[1].isdigit() else -1)
        if not cands:
            sys.exit(f"No checkpoint in {ckpt_dir}")
        args.ckpt = str(cands[-1])
    print(f"[ckpt] {args.ckpt}")

    state = torch.load(args.ckpt, map_location="cpu")
    rwkv_args = make_args(state, ctx_len=2048)
    print(f"[arch] n_layer={rwkv_args.n_layer} n_embd={rwkv_args.n_embd} vocab={rwkv_args.vocab_size}")

    from src.model import RWKV
    model = RWKV(rwkv_args)
    model.load_state_dict(state)
    model = model.to("cuda", dtype=torch.bfloat16).eval()

    from tokenizer.rwkv_tokenizer import TRIE_TOKENIZER
    tok = TRIE_TOKENIZER(str(RWKV_V5 / "tokenizer" / "rwkv_vocab_v20230424.txt"))

    ids = tok.encode(args.prompt)
    print(f"[prompt] {args.prompt!r}\n[encoded] {len(ids)} tokens")
    print("[generation] ", end="", flush=True)

    CHUNK_LEN = 16  # wkv7 kernel requires T % 16 == 0
    with torch.no_grad():
        for _ in range(args.tokens):
            window = ids[-rwkv_args.ctx_len:]
            pad = (-len(window)) % CHUNK_LEN
            padded = [0] * pad + window  # pad-from-front with EOD (token 0)
            x = torch.tensor([padded], device="cuda", dtype=torch.long)
            logits = model(x)
            next_tok = sample_logits(logits[0, -1], args.temp, args.top_p)
            ids.append(next_tok)
            try:
                piece = tok.decode([next_tok])
            except Exception:
                piece = "?"
            print(piece, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
