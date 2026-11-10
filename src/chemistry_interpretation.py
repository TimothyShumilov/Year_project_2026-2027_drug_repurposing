"""Rank Morgan bits by validation MAE degradation and decode their chemistry."""
from __future__ import annotations

import json
import hashlib
import inspect
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw, rdFingerprintGenerator

from affinity_eda import ROOT, save_json, sha256
from baseline_study import DATA, MODELS, PAIRED_DATA, OUT as STUDY_OUT, feature_arrays, take_features

OUT = ROOT/'results/chemistry_interpretation'
TARGETS = 2
TOP_BITS = 3
REPEATS = 5
SEED = 20261112


def environment(mol, center, radius):
    bonds = list(Chem.FindAtomEnvironmentOfRadiusN(mol,radius,center))
    atoms = {center}
    for idx in bonds:
        bond = mol.GetBondWithIdx(idx)
        atoms.update([bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()])
    return Chem.MolFragmentToSmiles(mol,atomsToUse=sorted(atoms),bondsToUse=bonds,
                                   isomericSmiles=True,canonical=True), sorted(atoms), bonds


def permutation_bits(target, val, arrays, width):
    model = joblib.load(MODELS/(target+'.joblib'))
    X = take_features(arrays,val.feature_index.to_numpy()).astype(np.float32)
    y = val.label.to_numpy()
    baseline = float(np.abs(y-model.predict(X)).mean())
    seed = int(hashlib.sha256(f'{SEED}|{target}'.encode()).hexdigest()[:16],16)
    rng = np.random.default_rng(seed)
    permutations = [rng.permutation(len(X)) for _ in range(REPEATS)]
    changed = X.copy(); records = []
    used = set(int(f) for e in model.estimators_ for f in e.tree_.feature if f>=0)
    for bit in range(width):
        varies = bit in used and np.any(X[:,bit]!=X[0,bit])
        for repeat, permutation in enumerate(permutations):
            if varies:
                changed[:,bit] = X[permutation,bit]
                error = float(np.abs(y-model.predict(changed)).mean())
            else:
                error = baseline
            records.append({'target_id':target,'bit':bit,'repeat':repeat,'pairs':len(val),
                'baseline_MAE':baseline,'permuted_MAE':error,'delta_MAE':error-baseline})
        changed[:,bit] = X[:,bit]
        if (bit+1)%512==0: print(f'Permutation {target}: {bit+1}/{width} bits',flush=True)
    return pd.DataFrame(records)


def cached_permutations(target, val, arrays, frozen):
    signature = {'function':hashlib.sha256(inspect.getsource(permutation_bits).encode()).hexdigest(),
        'frozen':sha256(STUDY_OUT/'final_baseline.json'),'model':sha256(MODELS/(target+'.joblib')),
        'seed':SEED,'repeats':REPEATS,'target':target}
    key = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:20]
    cache = ROOT/'.cache/chemical_permutation'/key
    cache.mkdir(parents=True,exist_ok=True)
    path = cache/'permutations.parquet'; marker = cache/'manifest.json'
    if marker.exists() and path.exists() and json.loads(marker.read_text())['sha256']==sha256(path):
        return pd.read_parquet(path)
    detail = permutation_bits(target,val,arrays,frozen['fingerprint']['n_bits'])
    detail.to_parquet(path,index=False)
    save_json(marker,{'signature':signature,'sha256':sha256(path)})
    return detail


def raw_environments(mol, generator):
    extra = rdFingerprintGenerator.AdditionalOutput()
    extra.CollectBitInfoMap()
    generator.GetSparseCountFingerprint(mol, additionalOutput=extra)
    return extra.GetBitInfoMap()


def run():
    frozen = json.loads((STUDY_OUT/'final_baseline.json').read_text())
    manifest = json.loads((MODELS/'manifest.json').read_text())
    if (manifest['specification']['selected']!=frozen['selected'] or
            manifest['specification']['seed']!=frozen['final_seed'] or
            manifest['specification']['signature']!=frozen['signature'] or
            not all(sha256(MODELS/n)==h for n,h in manifest['files'].items())):
        raise ValueError('Saved forests differ from the frozen baseline')
    if (not all(sha256(DATA/n)==h for n,h in frozen['signature']['data'].items()) or
            sha256(PAIRED_DATA/'fingerprints.npz')!=frozen['signature']['base_fingerprints']):
        raise ValueError('Frozen feature data changed')
    signature = {'implementation': sha256(Path(__file__)),
                 'frozen_baseline': sha256(STUDY_OUT/'final_baseline.json'),
                 'model_manifest': sha256(MODELS/'manifest.json'),
                 'targets': TARGETS, 'top_bits': TOP_BITS,'repeats':REPEATS,'seed':SEED}
    OUT.mkdir(parents=True, exist_ok=True)
    marker = OUT/'summary.json'
    if marker.exists():
        old = json.loads(marker.read_text())
        if old['signature']==signature and all(sha256(OUT/n)==h for n,h in old['outputs'].items()):
            return old
    pairs = pd.read_parquet(DATA/'pairs.parquet')
    counts = pairs.loc[pairs.scaffold_split.eq('train')].groupby('target_id').size().rename('n').reset_index()
    chosen = counts.sort_values(['n','target_id'], ascending=[False,True]).head(TARGETS).target_id.tolist()
    arrays = feature_arrays(frozen['selected'])
    n_bits = frozen['fingerprint']['n_bits']
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=frozen['fingerprint']['radius'],
        fpSize=n_bits, includeChirality=frozen['fingerprint']['include_chirality'])
    rows = []; occurrences = []; validation = []; targets = []; illustrations = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        details = list(pool.map(lambda target:cached_permutations(target,
            pairs.loc[pairs.target_id.eq(target)&pairs.scaffold_split.eq('validation')],arrays,frozen),chosen))
    detail = pd.concat(details,ignore_index=True)
    ranked = detail.groupby(['target_id','bit'],as_index=False).agg(
        delta_MAE=('delta_MAE','mean'),delta_SD=('delta_MAE','std'),baseline_MAE=('baseline_MAE','first'))
    ranked = ranked.sort_values(['target_id','delta_MAE','bit'],ascending=[True,False,True])
    ranked['rank'] = ranked.groupby('target_id').cumcount()+1
    for target in chosen:
        train = pairs.loc[pairs.target_id.eq(target)&pairs.scaffold_split.eq('train')]
        val = pairs.loc[pairs.target_id.eq(target)&pairs.scaffold_split.eq('validation')]
        model = joblib.load(MODELS/(target+'.joblib'))
        X = take_features(arrays, val.feature_index.to_numpy()).astype(np.float32)
        prediction = model.predict(X)
        target_ranked = ranked.loc[ranked.target_id.eq(target)].set_index('bit')
        bits = target_ranked.head(TOP_BITS).index.to_numpy()
        assert target_ranked.head(TOP_BITS).delta_MAE.gt(0).all()
        all_counters = {int(b):Counter() for b in bits}
        records = []
        for r in pd.concat([train, val]).itertuples():
            mol = Chem.MolFromSmiles(r.full_smiles)
            info = raw_environments(mol, generator)
            hits = set()
            for raw_id, envs in info.items():
                bit = raw_id % n_bits
                if bit not in all_counters: continue
                hits.add(bit)
                fragments = sorted({environment(mol,*e)[0] for e in envs})
                center,radius = sorted(envs,key=lambda e:(-e[1],e[0]))[0]
                records.append({'target_id':target,'row_id':int(r.Index),'compound_id':r.compound_id,
                    'split':r.scaffold_split,'bit':int(bit),'raw_id':int(raw_id),
                    'environment_smiles':'; '.join(fragments),'center':center,'radius':radius})
                if r.scaffold_split=='train': all_counters[bit][raw_id] += 1
            assert hits=={int(b) for b in bits if arrays[0][r.feature_index,b]}, 'Raw and folded Morgan disagree'
        decoded = pd.DataFrame(records)
        occurrences.extend(records)
        for rank,b in enumerate(bits,1):
            bit = int(b)
            raw_id = sorted(all_counters[bit],key=lambda r:(-all_counters[bit][r],r))[0]
            relevant = decoded.loc[decoded.bit.eq(bit)]
            dominant = relevant.loc[relevant.raw_id.eq(raw_id)]
            train_dom = dominant.loc[dominant.split.eq('train')].sort_values(['compound_id','row_id'])
            # A structure-only representative, independent of affinity and prediction.
            ref = train_dom.iloc[0]
            ref_smiles = pairs.loc[ref.row_id,'full_smiles']
            representative = dict(target_id=target,bit=bit,row_id=int(ref.row_id),
                compound_id=ref.compound_id,full_smiles=ref_smiles,raw_id=int(raw_id),
                center=int(ref.center),radius=int(ref.radius))
            illustrations.append(representative)
            mask = X[:,bit]>0
            dominant_rows = set(dominant.loc[dominant.split.eq('validation'),'row_id'])
            train_active = relevant.loc[relevant.split.eq('train'),'row_id'].nunique()
            val_dominant = np.array([idx in dominant_rows for idx in val.index])
            rows.append({'target_id':target,'target_name':val.target_name.iloc[0],'rank':rank,'bit':bit,
                'dominant_raw_id':int(raw_id),'train_active':train_active,'train_dominant':len(train_dom),
                'train_mapping_fraction':len(train_dom)/train_active,
                'train_distinct_raw_ids':int(relevant.loc[relevant.split.eq('train'),'raw_id'].nunique()),
                'environment_examples':'; '.join(sorted(set(train_dom.environment_smiles))),
                'validation_active':int(mask.sum()),'validation_inactive':int((~mask).sum()),
                'validation_dominant':int(val_dominant.sum()),
                'validation_mapping_fraction':float(val_dominant.sum()/mask.sum()),
                'delta_MAE':float(target_ranked.loc[bit,'delta_MAE']),
                'delta_SD':float(target_ranked.loc[bit,'delta_SD']),
                'measured_median_active':float(val.loc[mask,'label'].median()),
                'measured_median_inactive':float(val.loc[~mask,'label'].median()),
                'predicted_median_active':float(np.median(prediction[mask])),
                'predicted_median_inactive':float(np.median(prediction[~mask]))})
        validation.extend({'target_id':target,'row_id':int(r.Index),'compound_id':r.compound_id,
            'label':r.label,'prediction':prediction[i]} for i,r in enumerate(val.itertuples()))
        targets.append({'target_id':target,'target_name':val.target_name.iloc[0],
                        'train_pairs':len(train),'validation_pairs':len(val),
                        'baseline_MAE':float(np.abs(val.label.to_numpy()-prediction).mean())})
        print('Decoded chemical patterns:', target, flush=True)
    pd.DataFrame(rows).to_csv(OUT/'patterns.csv',index=False)
    ranked.to_csv(OUT/'bit_ranking.csv',index=False)
    detail.to_csv(OUT/'permutation_by_repeat.csv',index=False)
    pd.DataFrame(occurrences).to_parquet(OUT/'environment_occurrences.parquet',index=False)
    pd.DataFrame(validation).to_parquet(OUT/'validation_predictions.parquet',index=False)
    save_json(OUT/'illustrations.json',illustrations)
    envs = [(Chem.MolFromSmiles(r['full_smiles']),r['center'],r['radius']) for r in illustrations]
    png = Draw.DrawMorganEnvs(envs, molsPerRow=3, subImgSize=(300,230),useSVG=False,
        legends=[f"{r['target_id']}: bit {r['bit']} (r={r['radius']})" for r in illustrations])
    (OUT/'chemical_patterns.png').write_bytes(png)
    result = {'signature':signature,'selected':frozen['selected'],'seed':frozen['final_seed'],'targets':targets,
              'selection':'Two largest training cohorts; all Morgan bits ranked by mean validation MAE increase over five within-target permutations; top three per target decoded using train frequencies.',
              'outputs':{n:sha256(OUT/n) for n in
              ['patterns.csv','bit_ranking.csv','permutation_by_repeat.csv','environment_occurrences.parquet',
               'validation_predictions.parquet','illustrations.json','chemical_patterns.png']}}
    save_json(marker,result)
    return result


def patterns_table():
    p = pd.read_csv(OUT/'patterns.csv')
    return pd.DataFrame({
        'Белок / бит':[f'{r.target_id} / {r.bit}' for r in p.itertuples()],
        'Δ validation MAE ± SD':[
            f'{r.delta_MAE:+.4f} ± {r.delta_SD:.4f}' for r in p.itertuples()],
        'Доля показанного окружения, train / val':[
            f'{r.train_mapping_fraction:.0%} / {r.validation_mapping_fraction:.0%}' for r in p.itertuples()],
        'Пар val, бит 1 / 0':[f'{r.validation_active} / {r.validation_inactive}' for r in p.itertuples()],
        'Медиана измеренного pKi, бит 1 / 0':[
            f'{r.measured_median_active:.2f} / {r.measured_median_inactive:.2f}' for r in p.itertuples()]})
