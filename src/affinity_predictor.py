"""Inference for the frozen target-specific pKi Random Forest baseline."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator


class AffinityBaseline:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir/'config.json').read_text())
        for name in ['scikit-learn','rdkit']:
            actual = importlib.metadata.version(name)
            expected = self.config['versions'][name]
            if actual != expected:
                raise RuntimeError(f'{name}=={expected} is required; installed {actual}. Install requirements.txt.')
        fp = self.config['fingerprint']
        self.generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=fp['radius'],fpSize=fp['n_bits'],includeChirality=fp['include_chirality'])

    @property
    def targets(self):
        return sorted(self.config['targets'])

    def featurize(self, smiles):
        values = [smiles] if isinstance(smiles,str) else list(smiles)
        if not values:raise ValueError('At least one SMILES is required')
        width = self.config['fingerprint']['n_bits']
        X = np.zeros((len(values),width+8),dtype=np.float32)
        for i,value in enumerate(values):
            if not isinstance(value,str) or not value.strip():
                raise ValueError(f'SMILES at index {i} must be a nonempty string')
            mol = Chem.MolFromSmiles(value)
            if mol is None or mol.GetNumAtoms()==0:raise ValueError(f'Invalid SMILES at index {i}')
            # Preserve all components, charge and specified stereochemistry.
            canonical = Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)
            mol = Chem.MolFromSmiles(canonical)
            DataStructs.ConvertToNumpyArray(self.generator.GetFingerprint(mol),X[i,:width])
            X[i,width:] = [Descriptors.MolWt(mol),Descriptors.MolLogP(mol),Descriptors.TPSA(mol),
                Lipinski.NumHDonors(mol),Lipinski.NumHAcceptors(mol),
                Lipinski.NumRotatableBonds(mol),Lipinski.RingCount(mol),mol.GetNumHeavyAtoms()]
        if not np.isfinite(X).all():raise ValueError('Nonfinite molecular descriptors')
        return X

    @lru_cache(maxsize=4)
    def _forest(self,target_id):
        if target_id not in self.config['targets']:
            raise ValueError(f'Unsupported target {target_id!r}; see targets.json')
        entry = self.config['targets'][target_id]
        path = self.model_dir/entry['file']
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream,'sha256').hexdigest()
        if digest!=entry['sha256']:raise ValueError(f'Model checksum mismatch: {target_id}')
        return joblib.load(path)

    def predict(self,smiles,target_id):
        """Return an array of predicted pKi values for one supported UniProt ID."""
        forest = self._forest(target_id)
        return forest.predict(self.featurize(smiles))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--target',required=True,help='Human protein UniProt accession, e.g. P00918')
    parser.add_argument('--smiles',required=True,nargs='+')
    args = parser.parse_args()
    predictions = AffinityBaseline(args.model_dir).predict(args.smiles,args.target)
    print(json.dumps([{'target_id':args.target,'smiles':s,'predicted_pKi':float(p)}
                     for s,p in zip(args.smiles,predictions)],ensure_ascii=False,indent=2))
