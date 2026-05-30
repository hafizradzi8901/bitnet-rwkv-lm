import torch
import torch.nn as nn
import torch.nn.functional as F


def weight_quant(w: torch.Tensor) -> torch.Tensor:
    dt = w.dtype
    wf = w.detach().float()
    s = 1.0 / wf.abs().mean().clamp_(min=1e-5)
    return ((wf * s).round().clamp_(-1, 1) / s).to(dt)


def activation_quant(x: torch.Tensor) -> torch.Tensor:
    dt = x.dtype
    xf = x.detach().float()
    s = 127.0 / xf.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
    return ((xf * s).round().clamp_(-128, 127) / s).to(dt)


class BitLinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        x_q = x + (activation_quant(x) - x).detach()
        w_q = w + (weight_quant(w) - w).detach()
        out = F.linear(x_q, w_q, self.bias)
        return out.contiguous()


def get_ternary_codes(w: torch.Tensor) -> torch.Tensor:
    s = 1.0 / w.detach().abs().mean().clamp_(min=1e-5)
    return (w * s).round().clamp_(-1, 1).to(torch.int8)
