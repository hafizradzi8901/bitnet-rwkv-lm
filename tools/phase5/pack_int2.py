"""Phase 5b Part 1: pack BitLinear weights into INT2 + per-tensor scale.

Loads a trained .pth, applies weight_quant once, packs the resulting ternary
indices {-1, 0, +1} into 2 bits/weight (4 weights per byte), and writes a
new .pt file. Non-BitLinear weights (emb, head, ln_*, LoRA matrices) are
kept as bf16 unchanged.

Disk size: roughly 720 MB .pth -> 230 MB .pt for the 0.15B model. The big
saving is on the 90 M BitLinear params (8x reduction) but emb + head are the
storage majority (50 M + 50 M = 100 M params unchanged). Phase 5b Part 2's
Triton kernel will read this packed format directly without dequantizing.

Format (a torch-saved dict):
    {
        "_meta": {"format": "bitnet_v1", "n_layer": ..., "n_embd": ..., ...},
        "<bitlinear_path>": {
            "packed": <uint8 tensor>,      # INT2 packed, 4 vals/byte
            "scale":  <fp32 scalar>,        # mean_abs of original weight
            "shape":  (out_features, in_features),
        },
        "<other_path>": <bf16 tensor>,      # unchanged
    }

Encoding (packing 4 ternary values into 1 byte, low bits to high):
    -1 -> 00 (0)
     0 -> 01 (1)
    +1 -> 10 (2)
    byte = v0 | (v1 << 2) | (v2 << 4) | (v3 << 6)

Usage:
    python tools/phase5/pack_int2.py
    python tools/phase5/pack_int2.py --ckpt path/to/rwkv-N.pth --out custom.pt
    python tools/phase5/pack_int2.py --verify          # also run roundtrip check
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import torch  # noqa: E402

DEFAULT_CKPT_DIR = REPO_ROOT / "out" / "bitnet-rwkv7-150m"

BITLINEAR_SUFFIXES = (
    "att.key.weight", "att.value.weight",
    "att.receptance.weight", "att.output.weight",
    "ffn.key.weight", "ffn.value.weight",
)


def is_bitlinear_param(name: str) -> bool:
    return any(name.endswith(s) for s in BITLINEAR_SUFFIXES)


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


def pack_ternary(weight: torch.Tensor) -> tuple[torch.Tensor, float, tuple]:
    """Convert a weight tensor to (packed_uint8, scale, shape).

    scale = mean(|weight|) — the bit_linear.py weight_quant convention.
    Reconstructed weight: scale * unpack(packed). Identical to weight_quant(w)
    output modulo bf16 precision.
    """
    wf = weight.detach().float()
    scale = wf.abs().mean().clamp(min=1e-5).item()
    inv = 1.0 / scale
    # Ternary indices in {-1, 0, +1} as int8
    indices = (wf * inv).round().clamp(-1, 1).to(torch.int8)
    shape = tuple(indices.shape)

    # Map signed {-1, 0, +1} -> unsigned {0, 1, 2}, flatten, pad to /4
    indices_u = (indices + 1).to(torch.uint8).flatten()
    pad = (-indices_u.numel()) % 4
    if pad:
        indices_u = torch.cat([indices_u, torch.zeros(pad, dtype=torch.uint8)])

    # Pack 4 values per byte: byte = v0 | (v1<<2) | (v2<<4) | (v3<<6)
    quads = indices_u.view(-1, 4)
    packed = (quads[:, 0]
              | (quads[:, 1] << 2)
              | (quads[:, 2] << 4)
              | (quads[:, 3] << 6))
    return packed, scale, shape


def unpack_ternary(packed: torch.Tensor, scale: float, shape: tuple,
                   dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Reverse of pack_ternary. Returns ternary-valued tensor in target dtype."""
    n_total = 1
    for d in shape:
        n_total *= d
    v0 = packed & 0x03
    v1 = (packed >> 2) & 0x03
    v2 = (packed >> 4) & 0x03
    v3 = (packed >> 6) & 0x03
    flat = torch.stack([v0, v1, v2, v3], dim=1).flatten()
    flat = flat[:n_total]                          # drop padding
    indices = flat.to(torch.int8) - 1              # {0,1,2} -> {-1,0,+1}
    return (indices.to(dtype) * scale).view(shape)


def pack_state_dict(state: dict) -> tuple[dict, dict]:
    """Pack the BitLinear weights, leave others unchanged.
    Returns (packed_dict, stats)."""
    packed = {}
    n_packed = 0
    n_unchanged = 0
    bytes_orig = 0
    bytes_packed = 0
    for k, v in state.items():
        if not isinstance(v, torch.Tensor):
            packed[k] = v
            continue
        if is_bitlinear_param(k):
            p, s, sh = pack_ternary(v)
            packed[k] = {"packed": p, "scale": float(s), "shape": sh}
            n_packed += 1
            bytes_orig += v.numel() * v.element_size()
            bytes_packed += p.numel() + 4 + 8 * len(sh)  # packed bytes + scale + shape header
        else:
            packed[k] = v.to(torch.bfloat16) if v.dtype != torch.bfloat16 else v
            n_unchanged += 1
            bytes_orig += v.numel() * v.element_size()
            bytes_packed += packed[k].numel() * packed[k].element_size()
    stats = {
        "packed_tensors": n_packed,
        "unchanged_tensors": n_unchanged,
        "bytes_orig": bytes_orig,
        "bytes_packed": bytes_packed,
        "compression_ratio": bytes_orig / max(bytes_packed, 1),
    }
    return packed, stats


def verify_roundtrip(state: dict, packed: dict, sample_n: int = 5) -> bool:
    """For up to sample_n BitLinear tensors, unpack the packed form and compare
    to weight_quant applied directly to the original. They should be identical
    modulo bf16 precision."""
    sys.path.insert(0, str(REPO_ROOT))
    from model_bitnet.bit_linear import weight_quant

    bl_keys = [k for k in state.keys() if is_bitlinear_param(k)]
    sample = bl_keys[:sample_n]
    print(f"\n[verify] checking {len(sample)} BitLinear tensors")
    all_ok = True
    for k in sample:
        orig = state[k].detach()
        # weight_quant is what training-time fake-quant produced
        ref = weight_quant(orig.float()).to(torch.bfloat16)
        meta = packed[k]
        unp = unpack_ternary(meta["packed"], meta["scale"], meta["shape"],
                             dtype=torch.bfloat16)
        max_err = (ref - unp).abs().max().item()
        # bf16 has 7 mantissa bits → relative error ~1e-3; absolute err depends
        # on scale. We expect bit-identical output modulo a single-ulp rounding.
        ok = max_err < 1e-3 * meta["scale"] + 1e-6
        all_ok &= ok
        print(f"  {k:60s} max|ref-unp| = {max_err:.2e}  scale={meta['scale']:.4e}  "
              f"{'OK' if ok else 'FAIL'}")
    return all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None,
                    help="Path to .pth (default: latest in out/bitnet-rwkv7-150m/)")
    ap.add_argument("--out", default=None,
                    help="Output .pt path (default: <ckpt_stem>-packed.pt next to ckpt)")
    ap.add_argument("--verify", action="store_true",
                    help="Run a pack/unpack roundtrip check on a few tensors")
    args = ap.parse_args()

    ckpt = Path(args.ckpt) if args.ckpt else latest_checkpoint(DEFAULT_CKPT_DIR)
    if ckpt is None or not ckpt.is_file():
        sys.exit("No checkpoint found.")
    out_path = Path(args.out) if args.out else ckpt.with_name(ckpt.stem + "-packed.pt")
    print(f"[in]  {ckpt}")
    print(f"[out] {out_path}")

    state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    print(f"[load] {len(state)} tensors")

    packed, stats = pack_state_dict(state)
    print(f"[pack] {stats['packed_tensors']} BitLinear -> INT2, "
          f"{stats['unchanged_tensors']} other -> bf16")
    print(f"[size] orig: {stats['bytes_orig']/1e6:.1f} MB  "
          f"packed: {stats['bytes_packed']/1e6:.1f} MB  "
          f"({stats['compression_ratio']:.2f}x)")

    # Add metadata header
    packed["_meta"] = {
        "format": "bitnet_v1",
        "source_ckpt": str(ckpt.name),
        "stats": stats,
    }

    torch.save(packed, str(out_path))
    actual = out_path.stat().st_size
    print(f"[wrote] {out_path} ({actual/1e6:.1f} MB on disk)")

    if args.verify:
        ok = verify_roundtrip(state, packed)
        print(f"\n[verify] {'ALL OK' if ok else 'FAIL'}")
        if not ok:
            sys.exit(2)


if __name__ == "__main__":
    main()
