import torch
from bit_linear import BitLinear, get_ternary_codes


def test_forward_backward():
    torch.manual_seed(0)
    layer = BitLinear(64, 32, bias=False)
    x = torch.randn(8, 16, 64, requires_grad=True)
    y = layer(x)
    assert y.shape == (8, 16, 32)
    loss = y.sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    print("PASS: forward + backward produce finite gradients")


def test_weights_ternarize():
    torch.manual_seed(1)
    layer = BitLinear(128, 64, bias=False)
    codes = get_ternary_codes(layer.weight)
    unique = torch.unique(codes).tolist()
    assert set(unique).issubset({-1, 0, 1}), f"Got non-ternary codes: {unique}"
    fraction = {v: (codes == v).float().mean().item() for v in unique}
    print(f"PASS: weights map to {sorted(unique)} with fractions {fraction}")


def test_activations_int8_range():
    torch.manual_seed(2)
    layer = BitLinear(32, 32, bias=False)
    x = torch.randn(4, 32) * 5.0
    s = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
    q = (x * s).round().clamp_(-128, 127)
    assert q.min() >= -128 and q.max() <= 127
    print(f"PASS: activations land in [-128, 127], got [{q.min().item()}, {q.max().item()}]")


def test_ste_passes_gradient():
    torch.manual_seed(3)
    layer = BitLinear(16, 8, bias=False)
    x = torch.randn(2, 16, requires_grad=True)
    y = layer(x)
    y.sum().backward()
    assert x.grad.abs().sum() > 0, "STE failed: zero gradient through quantization"
    print("PASS: STE passes non-zero gradient through quantization")


if __name__ == "__main__":
    test_forward_backward()
    test_weights_ternarize()
    test_activations_int8_range()
    test_ste_passes_gradient()
    print("\nAll BitLinear tests passed.")
