"""Multitask regression over the frozen molecular affinity benchmark."""

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch import nn
from torch.nn import functional as F

from src.affinity_eda import sha256

REVISION = "c4c0d567a42d87ebcf6f75db8b03f1a92486886a"
REPOSITORY = f"https://huggingface.co/datasets/tim-shu/drug-affinity-multisource/resolve/{REVISION}"
FILES = {
    "prepared/benchmark/pairs.parquet": "0b5c46441b28d2a4667ade4394dc55f02c09c7177b26a83fa2cf2f19be66cd51",
    "prepared/benchmark/structures.parquet": "088ed8b7f897bc71642c4fbb240feaa5aa23675d0b925cb7105bf47d6f48ccb8",
    "prepared/benchmark/fingerprints.npz": "bca1f13aab751aff9fa843e13b240425eb402df397f98f8e61295519f0e98eb7",
    "baseline_study/prepared/extra_features.npz": "229320e751b04f34146f3a5dd8b52294a91ffd9f278808495b214d44c9f686c7",
    "baseline_study/validation_summary.csv": "2739dd65141be94f7ce4668250da1b5ead459859faa8b6d9a3cbd2262807fdea",
    "baseline_study/test_summary.csv": "d3b28ccea8978b0701861902e0f98139981f08a99fb9b01cbd9f583be35d5b70",
    "baseline_study/test_predictions.parquet": "2038cf81360eb64299f3909c19f11d6f3ce255a89afa64782315a1b4892af1ac",
}
PART_SIZES = {"train": 163330, "validation": 20427, "test": 21090}


def fetch_inputs(cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    files = {}
    for remote, checksum in FILES.items():
        destination = cache / Path(remote).name
        if destination.exists() and sha256(destination) == checksum:
            files[destination.name] = destination
            continue
        with NamedTemporaryFile(dir=cache, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            urlretrieve(f"{REPOSITORY}/{remote}", temporary)
            if sha256(temporary) != checksum:
                raise ValueError(f"Checksum mismatch: {remote}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        files[destination.name] = destination
    return files


@dataclass
class Split:
    molecules: np.ndarray
    molecule_index: np.ndarray
    target_index: np.ndarray
    observations: pd.DataFrame


@dataclass
class Benchmark:
    splits: dict[str, Split]
    target_ids: list[str]
    full: np.ndarray
    parent: np.ndarray
    counts: np.ndarray
    train_values: np.ndarray


@lru_cache(maxsize=1)
def load_benchmark(cache):
    """Use data already verified by fetch_inputs, including in training workers."""
    pairs = pd.read_parquet(cache / "pairs.parquet", columns=[
        "compound_id", "target_id", "feature_index", "label", "scaffold_split", "source",
    ])
    structures = pd.read_parquet(cache / "structures.parquet", columns=[
        "feature_index", "compound_id", "full_smiles", "parent_smiles", "scaffold", "scaffold_split",
    ]).set_index("feature_index").sort_index()
    assert pairs.notna().all().all() and structures.notna().all().all()
    assert np.isfinite(pairs["label"]).all()
    assert not pairs.duplicated(["compound_id", "target_id"]).any()
    assert structures.index.equals(pd.RangeIndex(len(structures)))
    assert pairs["scaffold_split"].value_counts().to_dict() == PART_SIZES
    for identity in ["compound_id", "full_smiles", "parent_smiles", "scaffold"]:
        assert structures.groupby(identity)["scaffold_split"].nunique().eq(1).all(), identity
    for column in ["compound_id", "scaffold_split"]:
        assert np.array_equal(pairs[column], structures.loc[pairs["feature_index"], column])

    target_ids = sorted(pairs["target_id"].unique())
    assert len(target_ids) == 162
    target_indexes = {target: index for index, target in enumerate(target_ids)}
    splits = {}
    for part in PART_SIZES:
        observations = pairs[pairs["scaffold_split"].eq(part)].reset_index(drop=True)
        molecules, molecule_index = np.unique(observations["feature_index"], return_inverse=True)
        target_index = observations["target_id"].map(target_indexes).to_numpy()
        assert len(np.unique(target_index)) == len(target_ids)
        splits[part] = Split(molecules, molecule_index, target_index, observations)
    train = splits["train"]
    train_values = np.full((len(train.molecules), len(target_ids)), np.nan, dtype=np.float32)
    train_values[train.molecule_index, train.target_index] = train.observations["label"]

    with np.load(cache / "fingerprints.npz") as vectors:
        assert np.array_equal(vectors["compound_ids"], structures["compound_id"])
        full, parent = vectors["full"], vectors["parent"]
    with np.load(cache / "extra_features.npz") as vectors:
        counts = vectors["full_counts"]
    assert full.shape == parent.shape == counts.shape == (len(structures), 2048)
    assert full.max() == parent.max() == 1 and full.any(axis=1).all()
    for start in range(0, len(full), 4096):
        block = slice(start, start + 4096)
        assert np.array_equal(counts[block] > 0, full[block])
    return Benchmark(splits, target_ids, full, parent, counts, train_values)


@dataclass(frozen=True)
class Architecture:
    width: int = 256
    residual: bool = False
    input_kind: str = "binary"
    loss: str = "mse"
    bit_mask: float = 0.0
    parent_view: float = 0.0


@dataclass(frozen=True)
class Training:
    batch_size: int = 1024
    learning_rate: float = 0.0015
    weight_decay: float = 0.0001
    max_epochs: int = 30
    patience: int = 6
    subset_seed: int = 2026
    threads: int = 2


class MorganMLP(nn.Module):
    def __init__(self, architecture, outputs):
        super().__init__()
        self.input = nn.Linear(2048, architecture.width)
        self.residual = nn.Linear(architecture.width, architecture.width) if architecture.residual else None
        self.output = nn.Linear(architecture.width, outputs)

    def forward(self, inputs):
        hidden = F.relu(self.input(inputs))
        if self.residual is not None:
            hidden = hidden + F.relu(self.residual(hidden))
        return self.output(hidden)


def batch_features(data, molecules, architecture, augmentation=None):
    source = data.counts if architecture.input_kind == "counts" else data.full
    inputs = source[molecules].astype(np.float32)
    if augmentation is not None and architecture.parent_view:
        use_parent = (torch.rand(len(molecules), generator=augmentation) < architecture.parent_view).numpy()
        inputs[use_parent] = data.parent[molecules[use_parent]]
    features = torch.from_numpy(inputs)
    if augmentation is not None and architecture.bit_mask:
        features.mul_(torch.rand(features.shape, generator=augmentation) >= architecture.bit_mask)
    return features


@torch.inference_mode()
def predict(model, data, part, architecture, batch_size):
    model.eval()
    split = data.splits[part]
    matrix = torch.cat([
        model(batch_features(data, split.molecules[start:start + batch_size], architecture))
        for start in range(0, len(split.molecules), batch_size)
    ]).numpy()
    return matrix[split.molecule_index, split.target_index]


def score(prediction, split):
    errors = prediction.astype(np.float64) - split.observations["label"].to_numpy()
    if not np.isfinite(errors).all():
        raise ValueError("Non-finite affinity predictions")
    target = split.target_index
    counts = np.bincount(target)
    return {
        "macro_MAE": float(np.mean(np.bincount(target, weights=np.abs(errors)) / counts)),
        "macro_RMSE": float(np.mean(np.sqrt(np.bincount(target, weights=errors**2) / counts))),
        "pair_MAE": float(np.abs(errors).mean()),
        "pairs": len(errors),
        "targets": len(counts),
    }


def train_subset(data, fraction, subset_seed):
    total = len(data.splits["train"].molecules)
    if fraction == 1:
        return np.arange(total)
    order = np.random.default_rng(subset_seed).permutation(total)
    return np.sort(order[:round(total * fraction)])


def fit(cache, architecture, training, seed, fraction):
    torch.set_num_threads(training.threads)
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    augmentation = torch.Generator().manual_seed(seed + 50000)
    data = load_benchmark(cache)
    subset = train_subset(data, fraction, training.subset_seed)
    molecules = data.splits["train"].molecules[subset]
    labels = data.train_values[subset]
    observed = np.isfinite(labels)
    counts = observed.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError(f"Train fraction {fraction} leaves at least one target without an observation")
    total = int(observed.sum())
    weights = torch.from_numpy((observed * (total / (len(counts) * counts))).astype(np.float32))
    targets = torch.from_numpy(np.nan_to_num(labels))
    model = MorganMLP(architecture, len(data.target_ids))
    with torch.no_grad():
        model.output.bias.copy_(torch.from_numpy(np.nanmean(labels, axis=0)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay)
    history = []
    best_error = float("inf")
    best_epoch = 0
    for epoch in range(1, training.max_epochs + 1):
        model.train()
        order = torch.randperm(len(molecules), generator=shuffle)
        for indexes in order.split(training.batch_size):
            features = batch_features(data, molecules[indexes.numpy()], architecture, augmentation)
            prediction = model(features)
            reference = targets[indexes]
            error = (prediction - reference).square() if architecture.loss == "mse" else F.huber_loss(
                prediction, reference, reduction="none", delta=1.0,
            )
            loss = (weights[indexes] * error).sum() / (len(indexes) * total / len(molecules))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        values = predict(model, data, "validation", architecture, training.batch_size)
        validation = score(values, data.splits["validation"])
        error = validation["macro_MAE"]
        history.append(error)
        if error < best_error:
            best_error = error
            best_epoch = epoch
            best_metrics = validation
            best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= training.patience:
            break
    return {
        "weights": best_weights,
        "architecture": asdict(architecture),
        "target_ids": data.target_ids,
        "dataset_revision": REVISION,
        "training": asdict(training),
        "seed": seed,
        "fraction": fraction,
        "train_molecules": len(molecules),
        "train_pairs": total,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "validation_history": history,
        "validation": best_metrics,
    }


def _cached_trial(cache, output, name, architecture, training, seed, fraction, source_hash):
    spec = {"dataset": REVISION, "source": source_hash, "torch": str(torch.__version__),
            "numpy": np.__version__, "architecture": asdict(architecture), "training": asdict(training),
            "seed": seed, "fraction": fraction}
    token = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
    path = output / f"{name}-{seed}-{token}.pt"
    if not path.exists():
        result = fit(cache, architecture, training, seed, fraction)
        with NamedTemporaryFile(dir=output, suffix=".pt", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(result, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        result = torch.load(path, weights_only=True)
    return {"name": name, "seed": seed, "fraction": fraction, "checkpoint": str(path),
            "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"],
            "train_molecules": result["train_molecules"], "train_pairs": result["train_pairs"],
            **result["validation"]}


def run_trials(cache, output, trials, training, seeds, jobs=1):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(Path(__file__))
    planned = [delayed(_cached_trial)(Path(cache), output, name, setup, training, seed, fraction, source_hash)
               for name, setup, fraction in trials for seed in seeds]
    return pd.DataFrame(Parallel(n_jobs=jobs)(planned))


def evaluate_checkpoint(path, data, part):
    record = torch.load(path, weights_only=True)
    if record["dataset_revision"] != REVISION or record["target_ids"] != data.target_ids:
        raise ValueError("Checkpoint does not match the benchmark target order")
    architecture = Architecture(**record["architecture"])
    model = MorganMLP(architecture, len(data.target_ids))
    model.load_state_dict(record["weights"], strict=True)
    torch.set_num_threads(record["training"]["threads"])
    values = predict(model, data, part, architecture, record["training"]["batch_size"])
    return values, score(values, data.splits[part])
