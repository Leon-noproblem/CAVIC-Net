"""FP16 gradients for bias-free SwinV2 key projections with padded tokens."""
from contextlib import contextmanager
from functools import partial

import torch
from torch.nn import functional as F


class _KeyWeightAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, weight, original_input):
        # Test exact zeros in the input's original dtype: underflow in the FP16 cast cannot hide a nonzero row.
        zero_rows = (original_input == 0).all(dim=-1)
        ctx.save_for_backward(original_input.to(projected.dtype), zero_rows)
        ctx.weight_dtype = weight.dtype
        return projected

    @staticmethod
    def backward(ctx, dy):
        x, zero = ctx.saved_tensors
        with torch.autocast(device_type=dy.device.type, enabled=False):
            g = dy.reshape(-1,dy.shape[-1])
            z = zero.reshape(-1)
            # Preserve the reduction shape and skip only terms with identically zero input vectors.
            safe_g = g.masked_fill(z[:,None],0)
            dw = safe_g.T @ x.reshape(-1,x.shape[-1])
        # dy goes unmodified through the NATIVE F.linear input backward. Any invalid true-token dX survives.
        return dy, dw.to(ctx.weight_dtype), None


def _forward(module, original, x):
    if not (torch.is_grad_enabled() and module.weight.requires_grad and torch.is_autocast_enabled(x.device.type)
            and torch.get_autocast_dtype(x.device.type)==torch.float16):
        return original(x)
    projected = F.linear(x,module.weight.detach(),None)
    return _KeyWeightAdjoint.apply(projected,module.weight,x.detach())


@contextmanager
def exact_zero_key_weight(module):
    """Wrap only bias-free HF SwinV2 Key projections in this module for the lifetime of forward AND backward."""
    layers = [(name,m) for name,m in module.named_modules() if name.endswith("attention.self.key")]
    if not layers or any(type(m) is not torch.nn.Linear or m.bias is not None for _,m in layers):
        raise ValueError("Expected Hugging Face SwinV2 bias-free attention.self.key projections")
    originals=[]
    try:
        for _,m in layers:
            originals.append((m,m.__dict__.get("forward")))
            m.forward=partial(_forward,m,m.forward)
        yield
    finally:
        for m,original_override in originals:
            if original_override is None:
                del m.forward
            else:
                m.forward=original_override
