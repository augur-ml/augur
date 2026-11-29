# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch==2.9.1"]
# ///
"""Compare compiled March encoder gradients with PyTorch CPU autograd."""

import json
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F


PROJECT = Path(__file__).resolve().parent.parent
ABS_TOL = 1e-6


def march_report():
    completed = subprocess.run(
        ["forge", "run", "--compiled", "examples/encoder_gradients.march"],
        cwd=PROJECT, capture_output=True, text=True,
    )
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    return json.loads(completed.stdout.splitlines()[-1])


def tensor(value, *, requires_grad=False):
    return torch.tensor(value, dtype=torch.float32, requires_grad=requires_grad)


def gelu_reference(fixture):
    x = tensor(fixture["x"], requires_grad=True)
    y = F.gelu(x, approximate="none")
    (dx,) = torch.autograd.grad(y, x, grad_outputs=tensor(fixture["dy"]))
    return {"y": y.detach(), "dx": dx}


def layer_norm_reference(fixture):
    x = tensor(fixture["x"], requires_grad=True)
    scale = tensor(fixture["scale"], requires_grad=True)
    bias = tensor(fixture["bias"], requires_grad=True)
    y = F.layer_norm(x, (x.shape[-1],), scale[0], bias[0], eps=1e-12)
    dx, dscale, dbias = torch.autograd.grad(y, (x, scale, bias), grad_outputs=tensor(fixture["dy"]))
    return {"dx": dx, "dscale": dscale, "dbias": dbias}


def attention_reference(fixture):
    q, k, v = (tensor(fixture[name], requires_grad=True) for name in ("q", "k", "v"))
    heads = int(fixture["heads"])
    tokens, width = q.shape

    def split_heads(values):
        return values.reshape(tokens, heads, width // heads).transpose(0, 1)

    y = F.scaled_dot_product_attention(split_heads(q), split_heads(k), split_heads(v))
    y = y.transpose(0, 1).reshape(tokens, width)
    dq, dk, dv = torch.autograd.grad(y, (q, k, v), grad_outputs=tensor(fixture["dy"]))
    return {"dq": dq, "dk": dk, "dv": dv}


def main():
    torch.set_num_threads(1)
    report = march_report()
    errors = {}
    for name, reference in (
        ("gelu", gelu_reference),
        ("layer_norm", layer_norm_reference),
        ("attention", attention_reference),
    ):
        fixture = report[name]
        errors[name] = {}
        for field, expected in reference(fixture).items():
            actual = tensor(fixture[field])
            torch.testing.assert_close(
                actual, expected, atol=ABS_TOL, rtol=0.0,
                msg=lambda detail: f"{name}.{field}\n{detail}",
            )
            errors[name][field] = (actual - expected).abs().max().item()
    print(json.dumps({"max_abs_errors": errors}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
