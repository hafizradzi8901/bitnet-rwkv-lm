"""Phase 5a: RNN-mode inference for BitNet-RWKV-7.

The big speed win for chat / RFT sample generation. Standard GPT-mode inference
re-encodes the entire prompt+history each token; RNN-mode caches a per-layer
state and processes one token at a time, so per-token cost is O(1) instead of
O(prompt_len). On the 0.15B model this turns ~1 tok/s into ~30 tok/s.

This module is a self-contained inference engine. It does NOT use the patched
RWKV-v5 model.py (which is training-only — uses the chunked wkv7 CUDA kernel
that requires T % 16 == 0). Instead it implements RWKV-7's pure-Python state
recurrence (adapted from RWKV-v7/rwkv_v7_demo_rnn.py), with two adaptations:

  1. BitLinear weights are pre-quantized at load time (apply weight_quant once,
     store as bf16 ternary tensor). Functionally identical to the fake-quant
     forward path used during training, but no per-step quant work.
  2. Activations are still quantized per-token via activation_quant (matches
     training's INT8 activation behavior).

Phase 5b will replace the bf16 ternary storage with INT2 packed weights + a
custom Triton kernel for INT8 x INT2 matmul. That gives an additional ~3x
speedup and ~5x VRAM reduction. This file's API stays the same.

Usage as a library:
    from tools.phase5.rnn_inference import RWKVRunner
    runner = RWKVRunner(ckpt_path)
    for tok in runner.generate(prompt, max_tokens=200, temperature=0.8):
        print(runner.tokenizer.decode([tok]), end="", flush=True)
"""

import os
import sys
import time
import types
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RWKV_V5 = REPO_ROOT / "RWKV-LM-main" / "RWKV-LM-main" / "RWKV-v5"
sys.path.insert(0, str(RWKV_V5))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

# Console encoding for Windows
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Match training-time env (RNN-mode doesn't actually use src/model.py, but
# the tokenizer module is shared)
os.environ.setdefault("RWKV_FLOAT_MODE", "bf16")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tokenizer.rwkv_tokenizer import TRIE_TOKENIZER  # noqa: E402
from model_bitnet.bit_linear import weight_quant, activation_quant  # noqa: E402

VOCAB_PATH = RWKV_V5 / "tokenizer" / "rwkv_vocab_v20230424.txt"

# Parameter paths in the state dict that were originally BitLinear and need
# weight_quant applied at load. Same list as model.py's BitLinear swap site.
BITLINEAR_SUFFIXES = (
    "att.key.weight", "att.value.weight",
    "att.receptance.weight", "att.output.weight",
    "ffn.key.weight", "ffn.value.weight",
)


def _is_bitlinear(name: str) -> bool:
    return any(name.endswith(s) for s in BITLINEAR_SUFFIXES)


@torch.no_grad()
def time_mixing(layer_id, H, N, x, x_prev, v_first, kv_state,
                x_r, x_w, x_k, x_v, x_a, x_g,
                w0, w1, w2, a0, a1, a2, v0, v1, v2,
                g1, g2, k_k, k_a, r_k,
                kw, vw, rw, ow, ln_w, ln_b):
    """One step of RWKV-7 time mixing. All tensors are 1D vectors / small
    matrices on GPU. kv_state is fp32 for numerical stability; everything
    else is the dtype of x (bf16). Returns (output, new_x_prev, new_kv_state,
    new_v_first)."""
    xx = x_prev - x
    xr = x + xx * x_r
    xw = x + xx * x_w
    xk = x + xx * x_k
    xv = x + xx * x_v
    xa = x + xx * x_a
    xg = x + xx * x_g

    # BitLinear matmuls — apply activation_quant on input to match training.
    r = rw @ activation_quant(xr)
    k = kw @ activation_quant(xk)
    v = vw @ activation_quant(xv)

    # Non-quantized projections (LoRA-like adapters stayed full precision)
    w = torch.tanh(xw @ w1) @ w2
    a = torch.sigmoid(a0 + (xa @ a1) @ a2)
    g = torch.sigmoid(xg @ g1) @ g2

    kk = k * k_k
    kk = F.normalize(kk.view(H, N), dim=-1, p=2.0).view(-1)
    k = k * (1 + (a - 1) * k_a)

    if layer_id == 0:
        v_first = v
    else:
        v = v + (v_first - v) * torch.sigmoid(v0 + (xv @ v1) @ v2)

    # Time decay (in fp32 for stability)
    w_f = w0 + w.float()
    w_f = torch.exp(-0.606531 * torch.sigmoid(w_f))  # 0.606531 = exp(-0.5)

    # The recurrence step (matches RWKV-7 reference)
    vk = v.view(H, N, 1) @ k.view(H, 1, N)
    ab = (-kk).view(H, N, 1) @ (kk * a).view(H, 1, N)
    kv_state = kv_state * w_f.view(H, 1, N) + kv_state @ ab.float() + vk.float()
    out = kv_state.to(x.dtype) @ r.view(H, N, 1)

    out = F.group_norm(out.view(1, H * N), num_groups=H,
                        weight=ln_w, bias=ln_b, eps=64e-5).view(H * N)
    out = out + ((r * k * r_k).view(H, N).sum(dim=-1, keepdim=True)
                  * v.view(H, N)).view(H * N)

    # Output projection — also BitLinear
    return ow @ activation_quant(out * g), x, kv_state, v_first


@torch.no_grad()
def channel_mixing(x, x_prev, x_k, kw, vw):
    xx = x_prev - x
    k = x + xx * x_k
    k = torch.relu(kw @ activation_quant(k)) ** 2
    return vw @ activation_quant(k), x


def load_for_rnn(ckpt_path: str | Path,
                 head_size: int = 64,
                 dtype: torch.dtype = torch.bfloat16,
                 device: str = "cuda"):
    """Load a trained .pth (or packed .pt) and prep it for RNN-mode inference.

    For raw .pth: applies weight_quant once to BitLinear weights so we don't
    pay that cost every forward.
    For packed .pt (Phase 5b format): unpacks INT2-packed BitLinear weights;
    they're already ternary so weight_quant is skipped.

    Always folds ln0 into emb and patches layer-0 v0/v1/v2 (which are unused).

    Returns (z, args) where z is a flat dict of GPU tensors and args holds
    n_layer, n_embd, head_size, n_head, vocab_size.
    """
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

    # Detect Phase 5b packed format by the _meta marker
    is_packed = (isinstance(state.get("_meta"), dict)
                 and state["_meta"].get("format") == "bitnet_v1")
    if is_packed:
        from tools.phase5.pack_int2 import unpack_ternary
        print(f"[load] packed format ({state['_meta']['format']}) — unpacking")
        full = {}
        for k, v in state.items():
            if k == "_meta":
                continue
            if isinstance(v, dict) and "packed" in v:
                # Reconstruct ternary weight in fp32; will get cast to dtype below
                full[k] = unpack_ternary(v["packed"], v["scale"], v["shape"],
                                          dtype=torch.float32)
            else:
                full[k] = v
        state = full

    n_embd = state["emb.weight"].shape[1]
    vocab_size = state["emb.weight"].shape[0]
    n_layer = 0
    while f"blocks.{n_layer}.ln1.weight" in state:
        n_layer += 1
    n_head = n_embd // head_size

    args = types.SimpleNamespace(
        n_embd=n_embd, n_layer=n_layer, vocab_size=vocab_size,
        head_size=head_size, n_head=n_head)

    z = {}
    n_quantized = 0
    for k, v in state.items():
        v = v.detach()
        if _is_bitlinear(k) and not is_packed:
            # Raw .pth path: apply weight_quant. (When loaded from packed format,
            # BitLinear weights are already ternary, so skip.)
            v = weight_quant(v.float())
            n_quantized += 1

        # Reference convention: w0 stays in fp32 for the time-decay math
        if k.endswith("att.w0"):
            v = v.float()
        else:
            v = v.to(dtype)

        v = v.squeeze()  # drop singleton dims (some params are stored as 1xN etc.)
        if k.endswith("att.r_k"):
            v = v.flatten()
        z[k] = v.to(device)

    # Pre-fold ln0 into emb (saves a layer-norm per token)
    z["emb.weight"] = F.layer_norm(z["emb.weight"], (n_embd,),
                                    weight=z["blocks.0.ln0.weight"],
                                    bias=z["blocks.0.ln0.bias"])
    # Layer 0 v_first machinery is unused; reference patches with a0/a1/a2
    z["blocks.0.att.v0"] = z["blocks.0.att.a0"]
    z["blocks.0.att.v1"] = z["blocks.0.att.a1"]
    z["blocks.0.att.v2"] = z["blocks.0.att.a2"]

    if is_packed:
        print(f"[load] n_layer={n_layer} n_embd={n_embd} n_head={n_head} "
              f"vocab={vocab_size} | INT2-unpacked BitLinear weights")
    else:
        print(f"[load] n_layer={n_layer} n_embd={n_embd} n_head={n_head} "
              f"vocab={vocab_size} | weight_quant applied to {n_quantized} BitLinear tensors")
    return z, args


def init_state(args, dtype: torch.dtype = torch.bfloat16,
               device: str = "cuda") -> List[torch.Tensor]:
    """Allocate fresh per-layer RNN state. Returns list of 3*n_layer tensors:
       [layer0.x_prev, layer0.kv, layer0.ffn_x_prev, layer1.x_prev, ...]
       kv is fp32 (numerical stability); the other two match input dtype."""
    state = []
    for _ in range(args.n_layer):
        state.append(torch.zeros(args.n_embd, dtype=dtype, device=device))
        state.append(torch.zeros((args.n_head, args.head_size, args.head_size),
                                  dtype=torch.float32, device=device))
        state.append(torch.zeros(args.n_embd, dtype=dtype, device=device))
    return state


@torch.no_grad()
def forward_one(z, args, token: int, state: List[torch.Tensor]) -> torch.Tensor:
    """Run one token through the model. Mutates state in-place. Returns logits
    over the vocab (1D tensor of shape (vocab_size,))."""
    x = z["emb.weight"][token]
    v_first = torch.empty_like(x)

    for i in range(args.n_layer):
        bbb = f"blocks.{i}."
        att = f"blocks.{i}.att."
        ffn = f"blocks.{i}.ffn."

        xx = F.layer_norm(x, (args.n_embd,),
                          weight=z[bbb + "ln1.weight"],
                          bias=z[bbb + "ln1.bias"])

        xx, state[i*3 + 0], state[i*3 + 1], v_first = time_mixing(
            i, args.n_head, args.head_size, xx,
            state[i*3 + 0], v_first, state[i*3 + 1],
            z[att + "x_r"], z[att + "x_w"], z[att + "x_k"], z[att + "x_v"],
            z[att + "x_a"], z[att + "x_g"],
            z[att + "w0"], z[att + "w1"], z[att + "w2"],
            z[att + "a0"], z[att + "a1"], z[att + "a2"],
            z[att + "v0"], z[att + "v1"], z[att + "v2"],
            z[att + "g1"], z[att + "g2"],
            z[att + "k_k"], z[att + "k_a"], z[att + "r_k"],
            z[att + "key.weight"], z[att + "value.weight"],
            z[att + "receptance.weight"], z[att + "output.weight"],
            z[att + "ln_x.weight"], z[att + "ln_x.bias"])
        x = x + xx

        xx = F.layer_norm(x, (args.n_embd,),
                          weight=z[bbb + "ln2.weight"],
                          bias=z[bbb + "ln2.bias"])
        xx, state[i*3 + 2] = channel_mixing(
            xx, state[i*3 + 2],
            z[ffn + "x_k"],
            z[ffn + "key.weight"], z[ffn + "value.weight"])
        x = x + xx

    x = F.layer_norm(x, (args.n_embd,),
                     weight=z["ln_out.weight"], bias=z["ln_out.bias"])
    # head is NOT BitLinear (we excluded it from quantization at training time)
    return z["head.weight"] @ x


def sample_logits(logits: torch.Tensor, temperature: float, top_p: float,
                  recent_tokens: list[int] | None = None,
                  rep_penalty: float = 1.0) -> int:
    logits = logits.float()
    if rep_penalty > 1.0 and recent_tokens:
        seen = list(set(recent_tokens))
        v = logits[seen]
        logits[seen] = torch.where(v > 0, v / rep_penalty, v * rep_penalty)
    if temperature <= 0:
        return int(logits.argmax(-1))
    probs = F.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        cum = sp.cumsum(-1)
        cutoff = (cum > top_p).float().argmax()
        sp[cutoff + 1:] = 0
        sp = sp / sp.sum()
        return int(si[torch.multinomial(sp, 1)])
    return int(torch.multinomial(probs, 1))


class RWKVRunner:
    """Convenience wrapper: load a checkpoint once, generate text many times
    sharing the encoder state across tokens but starting from fresh state per
    generate() call."""

    def __init__(self, ckpt_path: str | Path,
                 dtype: torch.dtype = torch.bfloat16,
                 device: str = "cuda"):
        self.dtype = dtype
        self.device = device
        self.z, self.args = load_for_rnn(ckpt_path, dtype=dtype, device=device)
        self.tokenizer = TRIE_TOKENIZER(str(VOCAB_PATH))

    def prefill(self, prompt: str, state: List[torch.Tensor] | None = None
                ) -> tuple[torch.Tensor, List[torch.Tensor]]:
        """Run all prompt tokens through the model, returning (last_logits, state).
        With N-token prompt this is O(N) — 30 tok/s prefill on 0.15B."""
        if state is None:
            state = init_state(self.args, self.dtype, self.device)
        ids = self.tokenizer.encode(prompt)
        if not ids:
            raise ValueError("Empty prompt after tokenization")
        out = None
        for tok in ids:
            out = forward_one(self.z, self.args, tok, state)
        return out, state

    def generate(self, prompt: str, max_tokens: int = 200,
                 temperature: float = 0.8, top_p: float = 0.9,
                 rep_penalty: float = 1.15, rep_window: int = 64,
                 stop_strings: tuple[str, ...] = ("\n\nUser:", "\n\nSystem:")
                 ):
        """Yield (token_int, decoded_piece_str) one at a time. Caller can
        accumulate or print as it goes."""
        out, state = self.prefill(prompt)
        generated: list[int] = []
        emitted = ""
        for _ in range(max_tokens):
            recent = generated[-rep_window:] if rep_window else None
            tok = sample_logits(out, temperature, top_p, recent, rep_penalty)
            if tok == 0:
                break
            generated.append(tok)
            try:
                piece = self.tokenizer.decode([tok])
            except Exception:
                piece = "?"
            emitted += piece
            yield tok, piece
            if any(s in emitted[-40:] for s in stop_strings):
                break
            out = forward_one(self.z, self.args, tok, state)
