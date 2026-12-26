"""Export the trained Morgan MLP for NumPy inference."""

import argparse
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


def export_weights(checkpoint: Path, output: Path) -> None:
    record = torch.load(checkpoint, map_location="cpu", weights_only=True)
    architecture = record["architecture"]
    if (
        architecture["input_kind"] != "binary"
        or architecture["depth"] != 1
        or architecture["head"] != "target_mixture"
    ):
        raise ValueError("Expected a single hidden layer and a per-target mixture head")

    targets = np.asarray(record["target_ids"], dtype=str)
    weights = {name: tensor.numpy() for name, tensor in record["weights"].items()}
    width = architecture["width"]
    if weights["input.weight"].shape != (width, 2048):
        raise ValueError("Expected 2048-bit Morgan fingerprints")

    # Group the four experts of each target so inference can select just one head.
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        target_ids=targets,
        input_weight=weights["input.weight"].T.copy(),
        input_bias=weights["input.bias"],
        score_weight=weights["output.scores.weight"].reshape(len(targets), 4, width),
        score_bias=weights["output.scores.bias"].reshape(len(targets), 4),
        gate_weight=weights["output.gates.weight"].reshape(len(targets), 4, width),
        gate_bias=weights["output.gates.bias"].reshape(len(targets), 4),
        output_bias=weights["output.bias"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", nargs="?", type=Path, default=ROOT / "results/dl_checkpoint_gpu/morgan_mlp.pt"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "api/weights.npz")
    args = parser.parse_args()
    export_weights(args.checkpoint, args.output)
