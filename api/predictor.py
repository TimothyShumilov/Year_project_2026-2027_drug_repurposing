"""NumPy inference for the trained multitask Morgan MLP."""

from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


class Predictor:
    def __init__(self) -> None:
        with np.load(Path(__file__).with_name("weights.npz"), allow_pickle=False) as weights:
            self.targets = weights["target_ids"].tolist()
            self._input_weight = weights["input_weight"]
            self._input_bias = weights["input_bias"]
            self._score_weight = weights["score_weight"]
            self._score_bias = weights["score_bias"]
            self._gate_weight = weights["gate_weight"]
            self._gate_bias = weights["gate_bias"]
            self._output_bias = weights["output_bias"]

        self._target_index = {target: i for i, target in enumerate(self.targets)}
        self._generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=len(self._input_weight), includeChirality=True
        )

    def predict(self, smiles: str, target_id: str) -> float:
        """Return the predicted pKi for one full structure and UniProt target."""
        if not isinstance(target_id, str) or target_id not in self._target_index:
            raise ValueError("Unknown target_id")
        target = self._target_index[target_id]

        # RDKit may treat trailing text as a molecule name or ignore invalid bytes.
        smiles = smiles.strip() if isinstance(smiles, str) else ""
        if not smiles or not smiles.isascii() or not smiles.isprintable() or " " in smiles:
            raise ValueError("Invalid SMILES")
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise ValueError("Invalid SMILES")

        # Binary fingerprints turn the first linear layer into a sum over active bits.
        bits = self._generator.GetFingerprint(molecule).GetOnBits()
        hidden = np.maximum(0, self._input_weight[list(bits)].sum(axis=0) + self._input_bias)
        scores = self._score_weight[target] @ hidden + self._score_bias[target]
        gates = self._gate_weight[target] @ hidden + self._gate_bias[target]
        weights = np.exp(gates - gates.max())
        return float(scores @ (weights / weights.sum()) + self._output_bias[target])
