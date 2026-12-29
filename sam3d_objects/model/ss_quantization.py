"""Reference weight-only INT8 implementation for dense SS transformer blocks."""

import torch
from torch import nn
from torch.nn import functional as F


class WeightOnlyInt8Linear(nn.Module):
    @torch.no_grad()
    def __init__(self, linear: nn.Linear):
        super().__init__()
        weight = linear.weight.detach().float()
        scale = (weight.abs().amax(dim=1, keepdim=True) / 127).clamp_min(
            torch.finfo(weight.dtype).tiny
        )
        self.register_buffer("qweight", (weight / scale).round_().clamp_(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale)
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.weight_dtype = linear.weight.dtype

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        dtype = self.weight_dtype
        if inputs.is_cuda and torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
        weight = self.qweight.to(dtype=dtype).mul_(self.scale)
        return F.linear(inputs, weight, self.bias)


def quantize_ss_transformer(generator: nn.Module) -> int:
    """Replace dense attention and MLP projections after loading the checkpoint."""
    blocks = generator.reverse_fn.backbone.blocks
    paths = [
        name
        for name, layer in blocks.named_modules()
        if type(layer) is nn.Linear and "adaLN_modulation" not in name.split(".")
    ]
    if not paths:
        raise ValueError("SS Generator has no eligible dense transformer projections")
    for name in paths:
        parent, _, child = name.rpartition(".")
        module = blocks.get_submodule(parent)
        setattr(module, child, WeightOnlyInt8Linear(getattr(module, child)).eval())
    return len(paths)
