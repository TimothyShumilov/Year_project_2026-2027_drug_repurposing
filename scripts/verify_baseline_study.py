"""Independently check the common cohort, predictions, selection and saved models."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from affinity_eda import save_json, sha256
from baseline_study import CONFIG, DATA, OUT, MODELS, PAIRED_DATA, descriptors, feature_arrays, take_features, fingerprint_spec, parameters


def main():
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    pairs = pd.read_parquet(DATA/'pairs.parquet')
    reference = pd.read_parquet(PAIRED_DATA/'pairs.parquet')
    pd.testing.assert_frame_equal(pairs, reference)
    from full_structure_data import DATA as FULL_DATA, OUT as FULL_OUT, aggregate, canonical_full, selected_component
    full_info = json.loads((FULL_OUT/'preparation.json').read_text())
    check('common cohort matches full-structure inputs exactly', len(pairs)==full_info['benchmark_pairs'] and pairs.target_id.nunique()==full_info['targets'])
    check('unique unambiguous labelled pairs', not pairs.duplicated(['compound_id','target_id']).any()
          and pairs.groupby('compound_id').full_smiles.nunique().max()==1 and np.isfinite(pairs.label).all())
    check('complete structures and selected inputs do not cross partitions',
          pairs.groupby('full_smiles').scaffold_split.nunique().max()==1 and
          pairs.groupby('parent_smiles').scaffold_split.nunique().max()==1)
    all_pairs = pd.read_parquet(FULL_DATA/'pairs.parquet')
    obs = pd.read_parquet(FULL_DATA/'observations.parquet')
    selected_obs = obs.merge(all_pairs[['compound_id','target_id','endpoint','source']],
                            on=['compound_id','target_id','endpoint','source'],validate='many_to_one')
    recomputed = selected_obs.groupby(['compound_id','target_id']).label.median()
    actual = all_pairs.set_index(['compound_id','target_id']).label
    check('every label is the median of observations of that full structure only', np.allclose(actual,recomputed.reindex(actual.index),rtol=0,atol=1e-12))
    check('main curated data has no component selection fields', 'parent_smiles' not in all_pairs and
          'parent_smiles' not in obs and not all_pairs.duplicated(['full_smiles','target_id']).any())
    check('recorded components are preserved in source structures', all(canonical_full(r.source_smiles)==r.full_smiles
          for r in obs.sample(100,random_state=42).itertuples()))
    # Regression: two salt forms of the same selected component retain distinct labels.
    smiles = ['CC[NH3+].[Cl-]','CC[NH3+].[Br-]']
    check('regression fixture shares an experimental selected component',selected_component(smiles[0])==selected_component(smiles[1]))
    fixture = pd.DataFrame({'compound_id':[canonical_full(s) for s in smiles], 'target_id':['protein']*2,
        'endpoint':['pKi']*2,'source':['ChEMBL']*2,'label':[7.,6.8],'source_record_id':['a','b'],'target_name':['p']*2})
    result,_,_,_ = aggregate(fixture)
    check('different complete forms never collapse into a median label',len(result)==2 and set(result.label)=={7.,6.8})
    check('scaffolds and molecules do not cross partitions',
          pairs.groupby('scaffold').scaffold_split.nunique().max()==1 and
          pairs.groupby('compound_id').scaffold_split.nunique().max()==1)
    prep = json.loads((OUT/'preparation.json').read_text())
    check('prepared inputs have verified checksums', all(sha256(DATA/n)==h for n,h in prep['outputs'].items()))
    check('source inputs have verified checksums', all(sha256(ROOT/n)==h for n,h in prep['signature']['inputs'].items()))
    usage = json.loads((OUT/'source_usage.json').read_text())
    for row in usage['sources']:
        block = pairs.loc[pairs.source.eq(row['source'])]
        check(row['source']+' source counts and percentages', len(block)==row['total'] and all(
            block.scaffold_split.eq(p).sum()==row[p] and np.isclose(100*row[p]/len(block),row[p+'_percent'])
            for p in ['train','validation','test']))
    structures = pd.read_parquet(DATA/'structures.parquet')
    check('feature indexes match structures', structures.feature_index.tolist()==list(range(len(structures))) and
          pairs.compound_id.eq(structures.set_index('feature_index').loc[pairs.feature_index,'compound_id'].to_numpy()).all())
    extra = np.load(DATA/'extra_features.npz')
    binary = np.load(PAIRED_DATA/'fingerprints.npz')
    check('count and binary fingerprints encode the same presence bits', np.array_equal(extra['full_counts']>0,binary['full']>0))
    check('descriptor matrices are finite and aligned', all(extra[n].shape==(len(structures),8) and np.isfinite(extra[n]).all()
          for n in ['full_descriptors','parent_descriptors']))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    sample = pd.concat([structures.sample(20, random_state=42),structures.loc[structures.has_extra_components].head(20)]).drop_duplicates('feature_index')
    for row in sample.itertuples():
        for representation in ['full','parent']:
            mol = Chem.MolFromSmiles(getattr(row,representation+'_smiles'))
            np.testing.assert_allclose(extra[representation+'_descriptors'][row.feature_index],descriptors(mol),rtol=1e-6,atol=1e-6)
        counts = np.zeros(2048,dtype=np.uint16)
        DataStructs.ConvertToNumpyArray(gen.GetCountFingerprint(Chem.MolFromSmiles(row.full_smiles)),counts)
        np.testing.assert_array_equal(counts,extra['full_counts'][row.feature_index])
    check('sample molecular properties and counts recomputed from SMILES', True)
    with np.load(DATA/'radius_fingerprints.npz') as radius_file:
        check('radius ablation includes radii 1 and 3', set(radius_file.files)=={'full_radius_1','full_radius_3'})
        for radius in [1, 3]:
            vectors = radius_file[f'full_radius_{radius}']
            check(f'radius {radius} vectors have the same width and binary encoding',
                  vectors.shape==(len(structures),CONFIG['fingerprint']['n_bits']) and
                  vectors.dtype==np.uint8 and np.isin(vectors,[0,1]).all())
            generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius,
                fpSize=CONFIG['fingerprint']['n_bits'],includeChirality=CONFIG['fingerprint']['include_chirality'])
            for row in sample.itertuples():
                expected_vector = np.zeros(CONFIG['fingerprint']['n_bits'],dtype=np.uint8)
                DataStructs.ConvertToNumpyArray(generator.GetFingerprint(Chem.MolFromSmiles(row.full_smiles)),expected_vector)
                np.testing.assert_array_equal(expected_vector,vectors[row.feature_index])
            check(f'radius {radius} sample vectors independently recomputed', True)
            for base in ['RF_full','RF_full_descriptors']:
                name = base+f'_radius{radius}'
                check(name+' changes only radius',
                      {k:v for k,v in CONFIG['variants'][name].items() if k!='radius'}==CONFIG['variants'][base] and
                      parameters(name)==parameters(base))
                arrays = feature_arrays(name)
                np.testing.assert_array_equal(arrays[0],vectors)
                if CONFIG['variants'][name]['descriptors']:
                    np.testing.assert_array_equal(arrays[1],extra['full_descriptors'])
                else:
                    check(name+' has no additional features',arrays[1] is None)
                del arrays
            del vectors
    check('radius variants use the intended matrices and identical added properties',True)
    with np.load(DATA/'size_fingerprints.npz') as size_file:
        check('width ablation includes 1024 and 4096 bits',set(size_file.files)=={'full_bits_1024','full_bits_4096'})
        for width in [1024,4096]:
            vectors = size_file[f'full_bits_{width}']
            check(f'{width}-bit vectors have the expected shape and binary encoding',
                  vectors.shape==(len(structures),width) and vectors.dtype==np.uint8 and np.isin(vectors,[0,1]).all())
            generator = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=width,includeChirality=True)
            for row in sample.itertuples():
                expected_vector = np.zeros(width,dtype=np.uint8)
                DataStructs.ConvertToNumpyArray(generator.GetFingerprint(Chem.MolFromSmiles(row.full_smiles)),expected_vector)
                np.testing.assert_array_equal(expected_vector,vectors[row.feature_index])
            check(f'{width}-bit sample vectors independently recomputed',True)
            for base in ['RF_full','RF_full_descriptors']:
                name = base+f'_bits{width}'
                spec = CONFIG['variants'][name]
                reference_parameters = parameters(base)
                reference_parameters['max_features'] = int(np.sqrt(CONFIG['fingerprint']['n_bits']+8*spec['descriptors']))
                check(name+' changes width with effective RF settings fixed',
                      {k:v for k,v in spec.items() if k not in {'n_bits','max_features'}}==CONFIG['variants'][base] and
                      parameters(name)==reference_parameters and reference_parameters['max_features']==45 and
                      fingerprint_spec(name)=={**CONFIG['fingerprint'],'n_bits':width})
                arrays = feature_arrays(name)
                np.testing.assert_array_equal(arrays[0],vectors)
                if spec['descriptors']:
                    np.testing.assert_array_equal(arrays[1],extra['full_descriptors'])
                else:
                    check(name+' has no additional features',arrays[1] is None)
                del arrays
            del vectors
    check('width variants use aligned intended matrices and identical added properties',True)
    summary = json.loads((OUT/'summary.json').read_text())
    frozen = json.loads((OUT/'final_baseline.json').read_text())
    check('frozen recipe records the effective selected fingerprint radius and width',frozen['fingerprint']==fingerprint_spec(frozen['selected']))
    check('trained implementation and configuration are current',
          summary['signature']['implementation']==sha256(ROOT/'src/baseline_study.py') and frozen['config']==CONFIG)
    cache = ROOT/summary['prediction_cache']
    heuristic = pd.read_parquet(cache/'heuristics.parquet').set_index('row_id')
    validation = pd.read_csv(OUT/'validation_by_seed.csv')
    expected = set(CONFIG['variants'])|set(CONFIG['heuristics'])
    check('all candidates are evaluated', set(validation.candidate)==expected)
    def recompute(pred, part, subset):
        gold = pairs.loc[pred.index]
        mask = gold.scaffold_split.eq(part)
        if subset=='changed': mask &= gold.fingerprint_changed
        error = gold.loc[mask,'label']-pred.loc[mask]
        groups = gold.loc[mask,'target_id']
        return error.abs().groupby(groups).mean().mean(), np.sqrt(error.pow(2).groupby(groups).mean()).mean()
    for name in expected:
        seeds = CONFIG['seeds'] if name in CONFIG['variants'] else [CONFIG['final_seed']]
        for seed in seeds:
            pred = (pd.read_parquet(cache/f'{name}_{seed}.parquet').set_index('row_id').prediction
                    if name in CONFIG['variants'] else heuristic[name])
            check(f'{name}/{seed} covers validation and test without duplicates', pred.index.is_unique and
                  set(pred.index)==set(pairs.index[~pairs.scaffold_split.eq('train')]) and np.isfinite(pred).all())
            for subset in ['all','changed']:
                row = validation.loc[validation.candidate.eq(name)&validation.seed.eq(seed)&validation.subset.eq(subset)].iloc[0]
                mae,rmse = recompute(pred,'validation',subset)
                np.testing.assert_allclose([mae,rmse],[row.MAE,row.RMSE],rtol=1e-12)
    check('all validation MAE and RMSE independently recomputed', True)
    rank = validation.query("subset == 'all'").groupby('candidate').MAE.mean().reset_index().sort_values(['MAE','candidate'])
    check('winner selected by validation only and fixed seed is prespecified', frozen['selected']==rank.iloc[0].candidate and
          np.isclose(frozen['validation_MAE'],rank.iloc[0].MAE) and frozen['validation_pairs']==int(pairs.scaffold_split.eq('validation').sum()) and
          frozen['selection_uses_all_sources'] and not frozen['test_used_for_selection'] and frozen['final_seed']==42)
    test = pd.read_parquet(OUT/'test_predictions.parquet')
    check('test predictions have matching labels and identifiers', test.scaffold_split.eq('test').all() and
          np.array_equal(test.label,pairs.loc[test.row_id,'label']) and
          np.array_equal(test.target_id,pairs.loc[test.row_id,'target_id']))
    test_metrics = pd.read_csv(OUT/'test_by_seed.csv')
    for (name,seed),block in test.groupby(['candidate','seed']):
        for subset in ['all','changed']:
            mae,rmse = recompute(block.set_index('row_id').prediction,'test',subset)
            row = test_metrics.loc[test_metrics.candidate.eq(name)&test_metrics.seed.eq(seed)&test_metrics.subset.eq(subset)].iloc[0]
            np.testing.assert_allclose([mae,rmse],[row.MAE,row.RMSE],rtol=1e-12)
    check('reported test errors recomputed from saved predictions', True)
    full = binary['full']
    for idx in pairs.loc[~pairs.scaffold_split.eq('train')].sample(20,random_state=42).index:
        row = pairs.loc[idx]
        train = pairs.loc[pairs.target_id.eq(row.target_id)&pairs.scaffold_split.eq('train')]
        values = train.label.to_numpy(); x = full[row.feature_index].astype(bool)
        neighbors = full[train.feature_index].astype(bool)
        scores = (neighbors & x).sum(axis=1)/(neighbors | x).sum(axis=1)
        best = np.argsort(-scores,kind='stable')[:5]
        expected_values = [values.mean(),np.median(values),values[best[0]] if scores[best[0]]>0 else np.median(values),
                           np.average(values[best],weights=scores[best]) if scores[best].sum()>0 else np.median(values)]
        np.testing.assert_allclose(heuristic.loc[idx,CONFIG['heuristics']],expected_values,rtol=1e-12)
    check('sample heuristic predictions use only same-target train labels', True)
    manifest = json.loads((MODELS/'manifest.json').read_text())
    check('saved forest checksums and identities', len(manifest['files'])==pairs.target_id.nunique() and
          manifest['specification']['selected']==frozen['selected'] and
          all(sha256(MODELS/n)==h for n,h in manifest['files'].items()))
    arrays = feature_arrays(frozen['selected'])
    for target in sorted(pairs.target_id.unique())[::54]:
        block = test.loc[test.target_id.eq(target)&test.candidate.eq(frozen['selected'])&test.seed.eq(42)].head(10)
        model = joblib.load(MODELS/(target+'.joblib'))
        check(target+' saved forest has the selected feature width and settings',
              model.n_features_in_==take_features(arrays,np.array([0])).shape[1] and
              all(model.get_params()[k]==v for k,v in frozen['parameters'].items()))
        if 'n_bits' in CONFIG['variants'][frozen['selected']]:
            check(target+' uses 45 sampled features at every tree',all(t.max_features_==45 for t in model.estimators_))
        np.testing.assert_allclose(model.predict(take_features(arrays,pairs.loc[block.row_id,'feature_index'].to_numpy())),
                                   block.prediction,rtol=0,atol=1e-12)
    check('serialized final forests reproduce saved test predictions', True)
    book = nbformat.read(ROOT/'EDA.ipynb',4); nbformat.validate(book)
    code = [c for c in book.cells if c.cell_type=='code']
    check('focused notebook fully executed without errors',len(code)==8 and all(c.execution_count is not None and
          not any(o.output_type=='error' for o in c.outputs) for c in code))
    check('notebook source table has current counts', all(f"{r['total']:,}".replace(',',' ') in book.cells[3].source for r in usage['sources']))
    save_json(OUT/'verification.json',{'verified_at_utc':datetime.now(timezone.utc).isoformat(),'checks':checks,
        'inputs':prep['outputs'],'final_baseline_sha256':sha256(OUT/'final_baseline.json'),
        'notebook_sha256':sha256(ROOT/'EDA.ipynb')})
    print(f'PASS: {len(checks)} baseline-study checks; {len(code)} executed notebook cells.')


if __name__=='__main__':
    main()
