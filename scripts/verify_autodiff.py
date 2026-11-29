# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch==2.9.1"]
# ///
"""Compare a complete SGD update for the compiled March MLP with PyTorch CPU."""

import json
import math
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F


PROJECT = Path(__file__).resolve().parent.parent


def march_report():
    completed = subprocess.run(
        ["forge", "run", "--compiled", "examples/autodiff_mlp.march"],
        cwd=PROJECT, capture_output=True, text=True,
    )
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    return json.loads(completed.stdout.splitlines()[-1])


def torch_update():
    torch.set_num_threads(1)
    x = torch.tensor([[-1.0, 2.0], [1.0, -1.0]], dtype=torch.float32)
    targets = torch.tensor([0, 1], dtype=torch.long)
    fixture = {
        "w1": [[0.5, -0.25], [0.25, 0.5], [1.0, 0.5]],
        "b1": [0.125, -0.25, 0.5],
        "w2": [[0.25, -0.5, 0.75], [-0.5, 0.25, -0.25]],
        "b2": [0.125, -0.125],
    }
    parameters = {name: torch.tensor(value, dtype=torch.float32, requires_grad=True) for name, value in fixture.items()}

    def loss():
        hidden = F.relu(F.linear(x, parameters["w1"], parameters["b1"]))
        logits = F.linear(hidden, parameters["w2"], parameters["b2"])
        return F.cross_entropy(logits, targets)

    optimizer = torch.optim.SGD(parameters.values(), lr=0.1)
    before = loss()
    before.backward()
    gradients = {name: param.grad.flatten().clone() for name, param in parameters.items()}
    optimizer.step()
    with torch.no_grad():
        return {
            "loss": before.item(),
            "updated_loss": loss().item(),
            "gradients": gradients,
            "parameters": {name: param.flatten() for name, param in parameters.items()},
        }


def main():
    actual = march_report()
    reference = torch_update()
    if not 0.0 <= actual["updated_loss"] < actual["loss"]:
        raise ValueError(f"March SGD did not lower loss: {actual['loss']} -> {actual['updated_loss']}")
    for field in ("loss", "updated_loss"):
        if not math.isclose(actual[field], reference[field], rel_tol=0.0, abs_tol=2e-7):
            raise ValueError(f"{field}: March {actual[field]} differs from PyTorch {reference[field]}")

    errors = {}
    for field in ("gradients", "parameters"):
        if actual[field].keys() != reference[field].keys():
            raise ValueError(f"unexpected {field} names: {actual[field].keys()}")
        largest = 0.0
        for name, expected in reference[field].items():
            got = torch.tensor(actual[field][name], dtype=torch.float32)
            torch.testing.assert_close(got, expected, atol=2e-7, rtol=0.0, msg=f"{field} for {name}")
            largest = max(largest, (got - expected).abs().max().item())
        errors[f"{field}_max_abs_error"] = largest
    print(json.dumps({"loss": actual["loss"], "updated_loss": actual["updated_loss"], **errors}, indent=2))


if __name__ == "__main__":
    main()
