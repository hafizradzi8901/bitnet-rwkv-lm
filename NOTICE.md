# Attribution

This project builds on two open-source reference implementations. The original code in this
repository (the BitLinear QAT module, the data/inference/RFT tooling, the training launchers, and
the BitNet↔RWKV integration) is licensed under the MIT License — see [LICENSE](LICENSE).

## RWKV-LM — Apache License 2.0
- Author: BlinkDL
- Source: https://github.com/BlinkDL/RWKV-LM
- Use: provides the RWKV-7 architecture and training loop. Five files were modified to add BitNet
  support and large-corpus handling (`src/model.py`, `src/trainer.py`, `src/dataset.py`,
  `src/binidx.py`, `train.py`); the modifications are described in the README. The upstream files
  remain under Apache-2.0; retain their license and headers when reproducing.

## BitNet — MIT License
- Author: Microsoft Corporation
- Source: https://github.com/microsoft/BitNet
- Use: reference for the b1.58 ternary-quantization formula and the packed 2-bit inference kernels
  mirrored in `tools/phase5/`.

Neither upstream repository is vendored in this repo; clone them separately to reproduce the full
training/inference stack.
