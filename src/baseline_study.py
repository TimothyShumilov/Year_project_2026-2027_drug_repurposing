"""Common-cohort baseline comparison; freeze selection before scoring test."""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor

from affinity_eda import ROOT, metrics, save_json, sha256
from full_structure_data import BENCHMARK as PAIRED_DATA, DATA as MULTI_DATA

CONFIG = json.loads((ROOT/'config/baseline_study.json').read_text())
DATA = MULTI_DATA/'baseline_study'
OUT = ROOT/'results/baseline_study'
MODELS = ROOT/'output/final_baseline_models'/f"v{CONFIG['version']}"
KEYS = ['compound_id', 'target_id']
LABELS = {
    'Mean': 'Среднее train', 'Median': 'Медиана train',
    'Tanimoto_1NN': 'Ближайшая молекула', 'Tanimoto_5NN': '5 похожих молекул',
    'RF_full': 'RF: полная структура', 'RF_parent': 'RF: один компонент',
    'RF_full_descriptors': 'RF: полная + 8 свойств',
    'RF_full_radius1': 'RF: полная, радиус 1',
    'RF_full_radius3': 'RF: полная, радиус 3',
    'RF_full_descriptors_radius1': 'RF: полная + 8 свойств, радиус 1',
    'RF_full_descriptors_radius3': 'RF: полная + 8 свойств, радиус 3',
    'RF_full_bits1024': 'RF: полная, 1024 бита',
    'RF_full_bits4096': 'RF: полная, 4096 бит',
    'RF_full_descriptors_bits1024': 'RF: полная + 8 свойств, 1024 бита',
    'RF_full_descriptors_bits4096': 'RF: полная + 8 свойств, 4096 бит',
    'RF_parent_descriptors': 'RF: компонент + 8 свойств',
    'RF_descriptors_only': 'RF: только 8 свойств',
    'RF_full_counts': 'RF: частоты фрагментов',
    'RF_full_leaf3': 'RF: минимум 3 в листе',
    'RF_full_leaf10': 'RF: минимум 10 в листе',
    'RF_full_dropout': 'RF: удаление 5% единиц train',
}


def input_hashes():
    return {str((PAIRED_DATA/n).relative_to(ROOT)): sha256(PAIRED_DATA/n)
            for n in ['pairs.parquet', 'structures.parquet', 'fingerprints.npz']}


def descriptors(mol):
    return [Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
            Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
            Lipinski.NumRotatableBonds(mol), Lipinski.RingCount(mol), mol.GetNumHeavyAtoms()]


def fingerprint_spec(name):
    """Effective vector settings; radius and width overrides are explicit per candidate."""
    spec = CONFIG['variants'].get(name, {})
    if spec.get('descriptors_only'):
        return None
    return {**CONFIG['fingerprint'], **{k:spec[k] for k in ['radius','n_bits'] if k in spec}}


def prepare():
    DATA.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    signature = {'config': CONFIG, 'inputs': input_hashes()}
    marker = OUT/'preparation.json'
    if marker.exists():
        prior = json.loads(marker.read_text())
        if prior['signature'] == signature and all((DATA/n).exists() and sha256(DATA/n) == h
                                                  for n, h in prior['outputs'].items()):
            return prior
    pairs = pd.read_parquet(PAIRED_DATA/'pairs.parquet').copy()
    structures = pd.read_parquet(PAIRED_DATA/'structures.parquet').copy()
    assert not pairs.duplicated(KEYS).any() and pairs.groupby('compound_id').full_smiles.nunique().max()==1
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    radii = sorted({spec.get('radius', 2) for spec in CONFIG['variants'].values()}-{2})
    radius_generators = {r: rdFingerprintGenerator.GetMorganGenerator(
        radius=r, fpSize=CONFIG['fingerprint']['n_bits'],
        includeChirality=CONFIG['fingerprint']['include_chirality']) for r in radii}
    radius_vectors = {f'full_radius_{r}': np.zeros((len(structures), CONFIG['fingerprint']['n_bits']), dtype=np.uint8)
                      for r in radii}
    widths = sorted({spec.get('n_bits', 2048) for spec in CONFIG['variants'].values()}-{2048})
    width_generators = {n: rdFingerprintGenerator.GetMorganGenerator(
        radius=CONFIG['fingerprint']['radius'], fpSize=n,
        includeChirality=CONFIG['fingerprint']['include_chirality']) for n in widths}
    width_vectors = {f'full_bits_{n}': np.zeros((len(structures), n), dtype=np.uint8) for n in widths}
    full_desc = np.empty((len(structures), 8), dtype=np.float32)
    parent_desc = np.empty_like(full_desc)
    counts = np.zeros((len(structures), 2048), dtype=np.uint16)
    max_count = 0
    for row in structures.itertuples():
        full = Chem.MolFromSmiles(row.full_smiles)
        parent = Chem.MolFromSmiles(row.parent_smiles)
        full_desc[row.feature_index] = descriptors(full)
        parent_desc[row.feature_index] = descriptors(parent)
        for radius, generator in radius_generators.items():
            DataStructs.ConvertToNumpyArray(generator.GetFingerprint(full),
                                           radius_vectors[f'full_radius_{radius}'][row.feature_index])
        for width, generator in width_generators.items():
            DataStructs.ConvertToNumpyArray(generator.GetFingerprint(full),
                                           width_vectors[f'full_bits_{width}'][row.feature_index])
        vector = gen.GetCountFingerprint(full)
        largest = max(vector.GetNonzeroElements().values(), default=0)
        max_count = max(max_count, largest)
        if largest > np.iinfo(np.uint16).max:
            raise ValueError('Increase count storage width; no records should be excluded')
        DataStructs.ConvertToNumpyArray(vector, counts[row.feature_index])
        if (row.feature_index+1) % 30000 == 0:
            print('Prepared study features:', row.feature_index+1, '/', len(structures), flush=True)
    assert np.isfinite(full_desc).all() and np.isfinite(parent_desc).all()
    pairs.to_parquet(DATA/'pairs.parquet', index=False)
    structures.to_parquet(DATA/'structures.parquet', index=False)
    np.savez_compressed(DATA/'extra_features.npz', full_descriptors=full_desc,
                        parent_descriptors=parent_desc, full_counts=counts)
    np.savez_compressed(DATA/'radius_fingerprints.npz', **radius_vectors)
    np.savez_compressed(DATA/'size_fingerprints.npz', **width_vectors)
    usage = pd.crosstab(pairs.source, pairs.scaffold_split).reindex(
        index=['ChEMBL', 'BindingDB', 'DrugCentral'], columns=['train', 'validation', 'test'], fill_value=0)
    usage['total'] = usage.sum(axis=1)
    usage.reset_index().to_csv(OUT/'source_counts.csv', index=False)
    for part in ['train', 'validation', 'test']:
        usage[part+'_percent'] = 100*usage[part]/usage.total
    save_json(OUT/'source_usage.json', {'sources': usage.reset_index().to_dict('records'),
        'pairs': len(pairs), 'targets': int(pairs.target_id.nunique()),
        'splits': pairs.scaffold_split.value_counts().to_dict(),
        'selection': CONFIG['selection']})
    training_features = np.unique(pairs.loc[pairs.scaffold_split.eq('train'), 'feature_index'])
    pd.DataFrame(full_desc[training_features], columns=CONFIG['descriptor_names']).describe().T.to_csv(
        OUT/'descriptor_train_summary.csv')
    diagnostics = {'multicomponent_pairs': int(pairs.has_extra_components.sum()),
        'changed_fingerprint_pairs': int(pairs.fingerprint_changed.sum()),
        'multicomponent_validation_pairs': int((pairs.has_extra_components & pairs.scaffold_split.eq('validation')).sum()),
        'changed_validation_pairs': int((pairs.fingerprint_changed & pairs.scaffold_split.eq('validation')).sum()),
        'descriptor_missing_values': int((~np.isfinite(full_desc)).sum()),
        'maximum_fragment_count': max_count}
    result = {'signature': signature, 'pairs': len(pairs), 'targets': int(pairs.target_id.nunique()),
        'diagnostics': diagnostics,
        'outputs': {n: sha256(DATA/n) for n in ['pairs.parquet', 'structures.parquet', 'extra_features.npz',
                                            'radius_fingerprints.npz', 'size_fingerprints.npz']}}
    save_json(marker, result)
    return result


def feature_arrays(name):
    spec = CONFIG['variants'][name]
    extra = np.load(DATA/'extra_features.npz')
    if spec.get('descriptors_only'):
        base = extra['full_descriptors']; additional = None
    elif spec.get('counts'):
        base = extra['full_counts']; additional = None
    else:
        fp = fingerprint_spec(name)
        radius, width = fp['radius'], fp['n_bits']
        if radius == 2 and width == 2048:
            base = np.load(PAIRED_DATA/'fingerprints.npz')[spec['representation']]
        elif width == 2048:
            if spec['representation'] != 'full':
                raise ValueError('Radius ablation currently uses complete structures only')
            base = np.load(DATA/'radius_fingerprints.npz')[f'full_radius_{radius}']
        else:
            if radius != 2 or spec['representation'] != 'full':
                raise ValueError('Width ablation currently uses radius 2 on complete structures only')
            base = np.load(DATA/'size_fingerprints.npz')[f'full_bits_{width}']
        additional = extra[spec['representation']+'_descriptors'] if spec.get('descriptors') else None
    return base, additional


def take_features(arrays, indices):
    base, extra = arrays
    selected = base[indices]
    return np.column_stack([selected, extra[indices]]) if extra is not None else selected


def parameters(name):
    return {**CONFIG['rf_parameters'], **{k: v for k, v in CONFIG['variants'][name].items()
                                       if k in {'min_samples_leaf','max_features'}}}


def fit_target(name, seed, target, frame, arrays, persist=False):
    train = frame.loc[frame.scaffold_split.eq('train')]
    evaluate = frame.loc[~frame.scaffold_split.eq('train')]
    X_train = take_features(arrays, train.feature_index.to_numpy())
    dropout = CONFIG['variants'][name].get('dropout', 0)
    if dropout:
        target_seed = int(hashlib.sha256(f'{seed}|{target}'.encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(target_seed)
        X_train = X_train.copy()
        X_train[rng.random(X_train.shape) < dropout] = 0
    model = RandomForestRegressor(**parameters(name), random_state=seed, n_jobs=1)
    model.fit(X_train, train.label.to_numpy())
    prediction = model.predict(take_features(arrays, evaluate.feature_index.to_numpy()))
    if persist:
        MODELS.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODELS/(target+'.joblib'), compress=3)
    # Test features may be predicted here; test labels are not scored until selection is saved.
    return pd.DataFrame({'row_id': evaluate.index, 'prediction': prediction})


def heuristic_target(target, frame, vectors):
    train = frame.loc[frame.scaffold_split.eq('train')]
    evaluate = frame.loc[~frame.scaffold_split.eq('train')]
    values = train.label.to_numpy()
    train_vectors = [vectors[i] for i in train.feature_index]
    median = float(np.median(values))
    nearest = []; weighted = []
    for idx in evaluate.feature_index:
        similarity = np.asarray(DataStructs.BulkTanimotoSimilarity(vectors[idx], train_vectors))
        best = np.argsort(-similarity, kind='stable')[:min(5, len(values))]
        nearest.append(float(values[best[0]]) if similarity[best[0]] > 0 else median)
        weights = similarity[best]
        weighted.append(float(np.average(values[best], weights=weights)) if weights.sum() > 0 else median)
    return pd.DataFrame({'row_id': evaluate.index, 'Mean': float(values.mean()), 'Median': median,
                         'Tanimoto_1NN': nearest, 'Tanimoto_5NN': weighted})


def metric_rows(name, seed, predictions, pairs, part):
    rows = []
    block = predictions.merge(pairs[['target_id', 'label', 'scaffold_split', 'fingerprint_changed']],
                              left_on='row_id', right_index=True, validate='one_to_one')
    block = block.loc[block.scaffold_split.eq(part)]
    for subset in ['all', 'changed']:
        selected = block if subset == 'all' else block.loc[block.fingerprint_changed]
        for target, group in selected.groupby('target_id', sort=True):
            error = group.label.to_numpy()-group.prediction.to_numpy()
            # Some changed-only slices contain a single row: rank correlation is undefined.
            result = metrics(group.label.to_numpy(), group.prediction.to_numpy()) if len(group)>1 else {
                'MAE': float(np.abs(error).mean()), 'RMSE': float(np.sqrt(np.square(error).mean())),
                'R2': None, 'Spearman': None}
            rows.append({'candidate': name, 'seed': seed, 'part': part, 'subset': subset,
                         'target_id': target, 'pairs': len(group), **result})
    return rows


def summarize(detail):
    numeric = ['MAE', 'RMSE', 'R2', 'Spearman']
    per_seed = detail.groupby(['candidate', 'seed', 'part', 'subset'], sort=True).agg(
        targets=('target_id', 'nunique'), pairs=('pairs', 'sum'),
        **{m: (m, 'mean') for m in numeric}).reset_index()
    summary = per_seed.groupby(['candidate', 'part', 'subset'], sort=True).agg(
        targets=('targets', 'first'), pairs=('pairs', 'first'),
        MAE=('MAE', 'mean'), MAE_sd=('MAE', 'std'), RMSE=('RMSE', 'mean'),
        R2=('R2', 'mean'), Spearman=('Spearman', 'mean')).reset_index()
    summary['MAE_sd'] = summary.MAE_sd.fillna(0)
    return per_seed, summary


def run():
    prep = prepare()
    pairs = pd.read_parquet(DATA/'pairs.parquet').reset_index(drop=True)
    structures = pd.read_parquet(DATA/'structures.parquet')
    signature = {'config': CONFIG, 'data': prep['outputs'],
                 'base_fingerprints': sha256(PAIRED_DATA/'fingerprints.npz'),
                 'implementation': sha256(Path(__file__))}
    cache_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    cache = ROOT/'.cache/baseline_study'/cache_id; cache.mkdir(parents=True, exist_ok=True)
    groups = list(pairs.groupby('target_id', sort=True))
    rows = []; timings = []
    heuristic_path = cache/'heuristics.parquet'
    if not heuristic_path.exists():
        started = time.perf_counter()
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
        vectors = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in structures.full_smiles]
        with ThreadPoolExecutor(max_workers=CONFIG['parallel_targets']) as pool:
            frames = list(pool.map(lambda item: heuristic_target(*item, vectors), groups))
        pd.concat(frames, ignore_index=True).sort_values('row_id').to_parquet(heuristic_path, index=False)
        save_json(cache/'heuristics.json', {'seconds': time.perf_counter()-started})
        del vectors
    heuristic = pd.read_parquet(heuristic_path)
    for name in CONFIG['heuristics']:
        prediction = heuristic[['row_id', name]].rename(columns={name: 'prediction'})
        rows.extend(metric_rows(name, CONFIG['final_seed'], prediction, pairs, 'validation'))
    print('Simple heuristics evaluated on validation.', flush=True)
    for name in CONFIG['variants']:
        arrays = None
        for seed in CONFIG['seeds']:
            path = cache/f'{name}_{seed}.parquet'; marker = path.with_suffix('.json')
            if not path.exists() or not marker.exists():
                if arrays is None: arrays = feature_arrays(name)
                started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=CONFIG['parallel_targets']) as pool:
                    futures = [pool.submit(fit_target, name, seed, target, frame, arrays)
                               for target, frame in groups]
                    frames = [future.result() for future in as_completed(futures)]
                pd.concat(frames, ignore_index=True).sort_values('row_id').to_parquet(path, index=False)
                save_json(marker, {'seconds': time.perf_counter()-started, 'sha256': sha256(path)})
            record = json.loads(marker.read_text())
            if sha256(path) != record['sha256']: raise ValueError('Prediction cache checksum mismatch')
            rows.extend(metric_rows(name, seed, pd.read_parquet(path), pairs, 'validation'))
            timings.append({'candidate': name, 'seed': seed, 'seconds': record['seconds']})
            print(name, seed, f"{record['seconds']:.1f} s", flush=True)
        del arrays
    detail = pd.DataFrame(rows)
    per_seed, table = summarize(detail)
    detail.to_csv(OUT/'validation_by_target.csv', index=False)
    per_seed.to_csv(OUT/'validation_by_seed.csv', index=False)
    table.to_csv(OUT/'validation_summary.csv', index=False)
    rank = table.query("subset == 'all'").sort_values(['MAE', 'candidate'])
    chosen = rank.iloc[0].candidate
    best_heuristic = rank.loc[rank.candidate.isin(CONFIG['heuristics'])].iloc[0].candidate
    frozen = {'selected': chosen, 'selection_metric': 'validation macro MAE averaged over RF seeds',
        'validation_MAE': float(rank.iloc[0].MAE), 'validation_pairs': int(rank.iloc[0].pairs),
        'validation_targets': int(rank.iloc[0].targets), 'selection_uses_all_sources': True,
        'test_used_for_selection': False, 'test_status': CONFIG['test_status'],
        'final_seed': CONFIG['final_seed'], 'evaluation_seeds': CONFIG['seeds'],
        'best_heuristic': best_heuristic, 'config': CONFIG, 'signature': signature,
        'parameters': parameters(chosen) if chosen in CONFIG['variants'] else None,
        'features': CONFIG['variants'].get(chosen, {'representation': 'full', 'method': chosen}),
        'fingerprint': fingerprint_spec(chosen),
        'cohort': {'pairs': len(pairs), 'targets': len(groups), 'parts': pairs.scaffold_split.value_counts().to_dict()}}
    # This file is written before any test error is calculated.
    save_json(OUT/'final_baseline.json', frozen)
    test_rows = []; predicted = []
    reporting = list(dict.fromkeys([*CONFIG['heuristics'], 'RF_full', chosen]))
    for name in reporting:
        seeds = CONFIG['seeds'] if name in CONFIG['variants'] else [CONFIG['final_seed']]
        for seed in seeds:
            prediction = (pd.read_parquet(cache/f'{name}_{seed}.parquet') if name in CONFIG['variants'] else
                          heuristic[['row_id', name]].rename(columns={name: 'prediction'}))
            test_rows.extend(metric_rows(name, seed, prediction, pairs, 'test'))
            frame = prediction.merge(pairs[KEYS+['label', 'scaffold_split']], left_on='row_id',
                                     right_index=True, validate='one_to_one')
            frame = frame.loc[frame.scaffold_split.eq('test')].copy()
            frame['candidate'] = name; frame['seed'] = seed; predicted.append(frame)
    test_detail = pd.DataFrame(test_rows)
    test_seed, test_summary = summarize(test_detail)
    test_detail.to_csv(OUT/'test_by_target.csv', index=False)
    test_seed.to_csv(OUT/'test_by_seed.csv', index=False)
    test_summary.to_csv(OUT/'test_summary.csv', index=False)
    pd.concat(predicted, ignore_index=True).to_parquet(OUT/'test_predictions.parquet', index=False)
    if chosen in CONFIG['variants']:
        marker = MODELS/'manifest.json'
        model_spec = {'signature': signature, 'selected': chosen, 'seed': CONFIG['final_seed']}
        cached = json.loads(marker.read_text()) if marker.exists() else {}
        if cached.get('specification') != model_spec:
            arrays = feature_arrays(chosen)
            with ThreadPoolExecutor(max_workers=CONFIG['parallel_targets']) as pool:
                checks = list(pool.map(lambda item: fit_target(chosen, CONFIG['final_seed'], *item, arrays,
                                                              persist=True), groups))
            reloaded = pd.concat(checks).sort_values('row_id').reset_index(drop=True)
            old = pd.read_parquet(cache/f'{chosen}_{CONFIG["final_seed"]}.parquet').reset_index(drop=True)
            assert np.array_equal(old.row_id, reloaded.row_id) and np.allclose(old.prediction, reloaded.prediction, rtol=0, atol=1e-12)
            save_json(marker, {'specification': model_spec,
                'files': {target+'.joblib': sha256(MODELS/(target+'.joblib')) for target, _ in groups}})
            del arrays
    output = {'selected': chosen, 'best_heuristic': best_heuristic, 'signature': signature,
              'training_seconds': sum(t['seconds'] for t in timings), 'timings': timings,
              'heuristic_seconds': json.loads((cache/'heuristics.json').read_text())['seconds'],
              'prediction_cache': str(cache.relative_to(ROOT)),
              'selection_sha256': sha256(OUT/'final_baseline.json')}
    save_json(OUT/'summary.json', output)
    return output


def display_table(path, candidates=None, subset='all'):
    frame = pd.read_csv(OUT/path).query('subset == @subset').copy()
    if candidates is not None: frame = frame.loc[frame.candidate.isin(candidates)]
    frame['Вариант'] = frame.candidate.map(LABELS)
    frame['MAE ± SD'] = frame.apply(lambda r: f'{r.MAE:.4f} ± {r.MAE_sd:.4f}', axis=1)
    return frame.sort_values('MAE')[['Вариант', 'MAE ± SD', 'RMSE', 'targets', 'pairs']].rename(
        columns={'targets': 'Мишеней', 'pairs': 'Пар'}).round({'RMSE': 4})


def plot_comparison():
    import matplotlib.pyplot as plt
    frame = pd.read_csv(OUT/'validation_summary.csv').query("subset == 'all'").sort_values('MAE', ascending=False)
    selected = json.loads((OUT/'final_baseline.json').read_text())['selected']
    fig, ax = plt.subplots(figsize=(9, max(5.2, len(frame)*0.36)))
    ax.barh(frame.candidate.map(LABELS), frame.MAE, xerr=frame.MAE_sd,
            color=['#2c7f73' if c == selected else '#a9b3bd' for c in frame.candidate], capsize=2)
    ax.set_xlabel('Validation MAE, pKi — меньше лучше')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); path = OUT/'validation_comparison.png'
    fig.savefig(path, dpi=160); plt.close(fig)
    return path
