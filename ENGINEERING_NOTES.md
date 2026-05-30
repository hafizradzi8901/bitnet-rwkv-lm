# Engineering notes — BitNet-RWKV-7

The build log for training a 0.15B-parameter BitNet 1.58-bit RWKV-7 model from scratch on an 8GB
GPU. The most useful part is **[Critical gotchas](#critical-gotchas)** — three numerical-stability
failure modes specific to quantization-aware training that each cost hours to diagnose.

---

## Architecture

- **RWKV-7 ("Goose" x070)** — a linear-attention sequence model: RNN-style constant-memory inference
  with transformer-level training parallelism. 0.15B params (`n_embd=768`, `n_layer=12`, `head_size=64`).
- **BitNet b1.58** — every `nn.Linear` in the backbone is replaced by a `BitLinear` whose weights are
  ternary `{−1, 0, +1}`. Scale `s = 1 / mean(|W|)`; `ternary = clamp(round(W·s), −1, 1)`. A
  straight-through estimator (STE) passes gradients through the rounding. Optimizer state and master
  weights stay fp32; the forward pass fake-quantizes each step.
- **Tokenizer** — RWKV World byte-level trie, so there's no OOV by construction.
- **Corpus** — ~9.9B tokens of mixed story/chat text, tokenized to a 20GB `binidx` pair.

## Training economics (single RTX 5060, 8GB)

- One "mini-epoch" = 1000 steps × micro-batch 4 × ctx-len 1024 ≈ **4.1M tokens**.
- Steady state: **~2.9 it/s ≈ 11.6K tokens/s** with `--no_compile --no_grad_cp`, peaking ~7.5GB VRAM.
- Chinchilla-optimal (~20 tokens/param) for 0.15B lands around 3B tokens; the BitNet over-training
  sweet spot is ~5B; one full corpus pass is ~9.9B tokens.

---

## Critical gotchas

These are the failure modes that are *specific to BitNet QAT* and not obvious from the papers.

### 1. `torch.compile` silently breaks the straight-through estimator → NaN
**Symptom:** loss goes NaN within ~300 steps.
**Cause:** TorchInductor fuses ops in a way that bypasses the STE's `.detach()` trick, so gradients
flow through `round()` (zero/undefined gradient) instead of around it. The custom WKV7 autograd
function compounds it.
**Rule:** train with `--no_compile`. The STE depends on a specific autograd graph that the compiler
is free to rewrite.

### 2. 8-bit AdamW annihilates BitNet's tiny gradients → loss explodes to billions
**Symptom:** loss explodes within ~60 steps (from fresh, or on resume).
**Cause:** BitNet QAT keeps master weights clustered near zero, so gradients are tiny. `AdamW8bit`'s
INT8 quantization of the second moment `v` rounds those tiny squared-grads to 0; combined with a
small `adam_eps`, updates become `m̂ / ε`, i.e. effectively multiplied by `1e18`. Weights detonate.
**Rule:** keep the optimizer state in fp32. The b1.58 hyperparameters assume an fp32 optimizer.

### 3. TorchScript scripts `BitLinear` into a no-op → weights never quantized
**Symptom:** no crash — but the model trains as if full-precision; ternary stats look wrong.
**Cause:** with JIT on, TorchScript scripts the `BitLinear` subclass as a plain pass-through, so the
fake-quant in the forward is skipped.
**Rule:** disable JIT for the BitLinear path; verify ternary weight statistics with `sanity_check.py`.

### 4. The >4B-token indexing boundary
**Symptom:** corrupt samples / wraparound once the corpus passes ~4B tokens.
**Cause:** 32-bit indexing into the `binidx` document offsets overflows.
**Fix:** int64 indices throughout the dataset reader.

---

## Roadmap (phased)

1. **Pretraining** — base language modeling on the full corpus (the long pole).
2. **Rejection-sampling fine-tuning (RFT)** — generate N candidates per held-out prompt, score them
   (length window, repetition rate, sentence-embedding style similarity, self-perplexity), keep the
   top-K, and retrain on the winners at a low LR to sharpen coherence and style.
3. **2-bit packed inference** — pack 4 ternary weights per byte and run packed kernels for ~5× lower
   inference VRAM and ~10–30 tokens/s, versus the bf16 fake-quant used during training.
4. **RNN-mode inference** — expose per-step state so chat caches state and only encodes new tokens,
   for a further large throughput win.

## Reproducing

The trained checkpoints and the tokenized corpus are not in this repo (size). To reproduce:
clone [RWKV-LM](https://github.com/BlinkDL/RWKV-LM), apply the five patches described in the
README's [Attribution](README.md#attribution-and-integration) section, point
`tools/parquet_to_binidx.py` at your own Parquet shards, and run `launch_train.py --no_compile`.
