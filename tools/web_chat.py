"""Local Gradio chat UI for BitNet-RWKV-7 checkpoints (RNN-mode inference).

Now uses Phase 5a RNN-mode inference: state is cached across tokens so
per-token cost is O(1) instead of O(prompt_len). Expect ~30 tok/s on 0.15B
vs the old ~1 tok/s GPT-mode. State is reset per chat turn (not yet shared
across turns — a future optimization that would speed up the second+ turn
of a conversation).

Usage:
    python tools/web_chat.py
    # opens http://127.0.0.1:7860 in your browser

Notes:
    - Holds VRAM while running. If training is also running, both will OOM.
      Stop training (Ctrl-C) first.
    - Prompt + history is capped at trained ctx_len (~1024 tokens) for output
      quality. RWKV-7's state can carry more, but the model didn't train on
      longer sequences.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import toolchain  # noqa: E402
toolchain.setup(verbose=False)

import torch  # noqa: E402
import gradio as gr  # noqa: E402

from tools.phase5.rnn_inference import RWKVRunner  # noqa: E402

DEFAULT_CKPT_DIR = REPO_ROOT / "out" / "bitnet-rwkv7-150m"

# Module-level cache so the model survives across chat turns
_RUNNER: RWKVRunner | None = None
_CURRENT_CKPT: str | None = None


def list_checkpoints() -> list[str]:
    if not DEFAULT_CKPT_DIR.is_dir():
        return []
    paths = list(DEFAULT_CKPT_DIR.glob("*.pth"))

    def sort_key(p: Path):
        if p.stem == "rwkv-init":
            return (1, 0)
        try:
            return (0, -int(p.stem.split("-")[1]))  # newest first
        except (IndexError, ValueError):
            return (0, 0)
    paths.sort(key=sort_key)
    return [str(p) for p in paths]


def ensure_runner(ckpt_path: str):
    """Load model on first request, swap if user picks a different checkpoint."""
    global _RUNNER, _CURRENT_CKPT
    if ckpt_path == _CURRENT_CKPT and _RUNNER is not None:
        return
    if _RUNNER is not None:
        del _RUNNER
        _RUNNER = None
        torch.cuda.empty_cache()
    print(f"[load] {ckpt_path}", flush=True)
    _RUNNER = RWKVRunner(ckpt_path)
    _CURRENT_CKPT = ckpt_path
    print(f"[load] ready", flush=True)


def render_chat(history, message: str, system_prompt: str) -> str:
    """Render messages-format history into RWKV training-time chat format."""
    parts = []
    if system_prompt and system_prompt.strip():
        parts.append(f"System: {system_prompt.strip()}\n\n")
    for turn in history or []:
        role = turn.get("role")
        content = turn.get("content") or ""
        if role == "user":
            parts.append(f"User: {content}\n\n")
        elif role == "assistant":
            parts.append(f"Assistant: {content}\n\n")
        elif role == "system":
            parts.append(f"System: {content}\n\n")
    parts.append(f"User: {message}\n\nAssistant:")
    return "".join(parts)


def chat_fn(message, history, system_prompt, ckpt, temperature, top_p,
            max_tokens, rep_penalty, rep_window):
    if not ckpt:
        yield "ERROR: pick a checkpoint from the dropdown."
        return
    try:
        ensure_runner(ckpt)
    except Exception as e:
        yield f"ERROR loading {ckpt}: {e}"
        return

    full_prompt = render_chat(history, message, system_prompt)
    n_prompt_tok = len(_RUNNER.tokenizer.encode(full_prompt))
    print(f"[gen] prompt {n_prompt_tok} tok | temp={temperature} "
          f"top_p={top_p} max={max_tokens} rep={rep_penalty}/{rep_window}",
          flush=True)
    if n_prompt_tok > 1000:
        yield (f"⚠ prompt is {n_prompt_tok} tokens — past trained ctx_len. "
               f"Output may degrade.\n\n")

    out_text = ""
    for tok, piece in _RUNNER.generate(
            full_prompt,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            rep_penalty=float(rep_penalty),
            rep_window=int(rep_window),
    ):
        out_text += piece
        yield out_text


def main():
    ckpts = list_checkpoints()
    if not ckpts:
        print(f"No checkpoints in {DEFAULT_CKPT_DIR}", file=sys.stderr)
        print(f"Train first or copy a .pth into that directory.", file=sys.stderr)
        sys.exit(1)
    default_ckpt = ckpts[0]
    print(f"[init] {len(ckpts)} checkpoint(s); default = {Path(default_ckpt).name}",
          flush=True)

    desc = ("RNN-mode inference (~30 tok/s on 0.15B). State is reset per turn. "
            "Trained ctx_len=1024 — keep system + history under that for best output. "
            "To refresh the checkpoint list after training writes new ones, "
            "restart this script.")

    demo = gr.ChatInterface(
        fn=chat_fn,
        title="BitNet-RWKV-7 local chat",
        description=desc,
        additional_inputs=[
            gr.Textbox(label="System prompt (optional)", value="", lines=3,
                       placeholder=("e.g. You are a creative fiction writer. "
                                    "Continue the user's story in vivid "
                                    "third-person narrative...")),
            gr.Dropdown(choices=ckpts, value=default_ckpt, label="Checkpoint"),
            gr.Slider(0.0, 2.0, value=0.8, step=0.05,
                      label="Temperature (0 = greedy)"),
            gr.Slider(0.0, 1.0, value=0.9, step=0.01, label="Top-P"),
            gr.Slider(1, 1024, value=200, step=1, label="Max tokens"),
            gr.Slider(1.0, 1.5, value=1.15, step=0.01,
                      label="Repetition penalty (1.0 = off, 1.15 = mild, 1.3 = strong)"),
            gr.Slider(0, 256, value=64, step=8,
                      label="Repetition window (look back N generated tokens)"),
        ],
        additional_inputs_accordion=gr.Accordion("Settings", open=True),
    )
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)


if __name__ == "__main__":
    main()
