"""Audit permutation ranking, chemical decoding and the executed report."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from affinity_eda import sha256,save_json
from baseline_study import DATA,MODELS,OUT as STUDY_OUT,feature_arrays,take_features
from chemistry_interpretation import OUT,TARGETS,TOP_BITS,REPEATS,SEED


def main():
    checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    info=json.loads((OUT/'summary.json').read_text())
    frozen=json.loads((STUDY_OUT/'final_baseline.json').read_text())
    check('current implementation and frozen model',
        info['signature']['implementation']==sha256(ROOT/'src/chemistry_interpretation.py') and
        info['signature']['frozen_baseline']==sha256(STUDY_OUT/'final_baseline.json') and
        info['signature']['model_manifest']==sha256(MODELS/'manifest.json'))
    check('all output checksums match',all(sha256(OUT/n)==h for n,h in info['outputs'].items()))
    manifest=json.loads((MODELS/'manifest.json').read_text())
    check('saved forests unchanged',all(sha256(MODELS/n)==h for n,h in manifest['files'].items()))
    p=pd.read_parquet(DATA/'pairs.parquet')
    counts=p.loc[p.scaffold_split.eq('train')].groupby('target_id').size().rename('n').reset_index()
    targets=counts.sort_values(['n','target_id'],ascending=[False,True]).head(TARGETS).target_id.tolist()
    check('targets chosen using training counts only',targets==[t['target_id'] for t in info['targets']])
    patterns=pd.read_csv(OUT/'patterns.csv')
    check('chemical annotations refer to the actual selected bits',
        patterns.groupby('target_id').bit.apply(list).to_dict()==
        {'P00918':[1489,1171,833],'P14416':[231,1295,1482]})
    ranking=pd.read_csv(OUT/'bit_ranking.csv')
    detail=pd.read_csv(OUT/'permutation_by_repeat.csv')
    predictions=pd.read_parquet(OUT/'validation_predictions.parquet')
    occurrences=pd.read_parquet(OUT/'environment_occurrences.parquet')
    illustrations=json.loads((OUT/'illustrations.json').read_text())
    arrays=feature_arrays(frozen['selected']);width=frozen['fingerprint']['n_bits']
    nitrogen_context=Chem.MolFromSmarts('[N;H2]-S(=O)(=O)')
    ca_val=p.loc[p.target_id.eq('P00918')&p.scaffold_split.eq('validation')]
    nitrogen_rows=ca_val.loc[arrays[0][ca_val.feature_index.to_numpy(),1171]>0]
    check('NH2 context statistic in chemical explanation is reproduced',len(nitrogen_rows)==489 and
        sum(Chem.MolFromSmiles(s).HasSubstructMatch(nitrogen_context) for s in nitrogen_rows.full_smiles)==476)
    check('all bits assessed five times without attribution-based preselection',
        len(detail)==TARGETS*width*REPEATS and set(detail.target_id)==set(targets) and
        not detail.duplicated(['target_id','bit','repeat']).any() and
        detail.groupby('target_id').bit.nunique().eq(width).all() and
        detail.groupby(['target_id','bit']).repeat.apply(lambda x:set(x)==set(range(REPEATS))).all())
    recomputed=detail.groupby(['target_id','bit'],as_index=False).agg(
        delta_MAE=('delta_MAE','mean'),delta_SD=('delta_MAE','std'),baseline_MAE=('baseline_MAE','first'))
    recomputed=recomputed.sort_values(['target_id','delta_MAE','bit'],ascending=[True,False,True])
    recomputed['rank']=recomputed.groupby('target_id').cumcount()+1
    for col in ['delta_MAE','delta_SD','baseline_MAE']:
        np.testing.assert_allclose(recomputed[col],ranking[col],atol=1e-12,rtol=0)
    check('full ranking and reported top three follow mean MAE degradation',
        np.array_equal(recomputed.bit,ranking.bit) and np.array_equal(recomputed['rank'],ranking['rank']) and
        patterns.groupby('target_id').bit.apply(list).to_dict()==
        ranking.loc[ranking['rank'].le(TOP_BITS)].groupby('target_id').bit.apply(list).to_dict())
    np.testing.assert_allclose(detail.permuted_MAE-detail.baseline_MAE,detail.delta_MAE,atol=1e-12,rtol=0)
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=frozen['fingerprint']['radius'],fpSize=width,
                                                  includeChirality=frozen['fingerprint']['include_chirality'])
    check('decoded records are unique and use only train and validation',
        not occurrences.duplicated(['target_id','row_id','bit','raw_id']).any() and
        set(occurrences.split)=={'train','validation'} and
        np.array_equal(occurrences.split,p.loc[occurrences.row_id,'scaffold_split']) and
        np.array_equal(occurrences.compound_id,p.loc[occurrences.row_id,'compound_id']))
    # Independent sparse-count generation checks all recorded IDs and folded bits.
    for row_id,block in occurrences.groupby('row_id'):
        mol=Chem.MolFromSmiles(p.loc[row_id,'full_smiles'])
        raw=gen.GetSparseCountFingerprint(mol).GetNonzeroElements()
        for r in block.itertuples():
            assert r.raw_id in raw and r.raw_id%width==r.bit
            assert arrays[0][p.loc[row_id,'feature_index'],r.bit]==1
    check('every chemical environment reproduces its original ID and folded bit',True)
    for target in targets:
        val=p.loc[p.target_id.eq(target)&p.scaffold_split.eq('validation')]
        model=joblib.load(MODELS/(target+'.joblib'))
        X=take_features(arrays,val.feature_index.to_numpy()).astype(np.float32)
        predicted=model.predict(X);y=val.label.to_numpy()
        saved=predictions.loc[predictions.target_id.eq(target)].set_index('row_id').loc[val.index]
        check(target+' all validation rows retain their original labels',len(saved)==len(val) and
              np.array_equal(saved.label,val.label) and np.array_equal(saved.compound_id,val.compound_id))
        np.testing.assert_allclose(saved.prediction,predicted,atol=1e-12,rtol=0)
        target_detail=detail.loc[detail.target_id.eq(target)]
        baseline=float(np.mean(np.abs(y-predicted)))
        check(target+' full-cohort baseline and denominators match',
              target_detail.pairs.eq(len(val)).all() and
              np.allclose(target_detail.baseline_MAE,baseline,atol=1e-12,rtol=0))
        seed=int(hashlib.sha256(f'{SEED}|{target}'.encode()).hexdigest()[:16],16)
        rng=np.random.default_rng(seed)
        orders=[rng.permutation(len(val)) for _ in range(REPEATS)]
        bits=patterns.loc[patterns.target_id.eq(target),'bit'].tolist()
        audit_bits=sorted(set(bits+list(range(0,width,257))+[width-1]))
        for bit in audit_bits:
            for repeat,order in enumerate(orders):
                modified=X.copy();modified[:,bit]=X[order,bit]
                error=np.mean(np.abs(y-model.predict(modified)))
                expected=target_detail.loc[target_detail.bit.eq(bit)&target_detail.repeat.eq(repeat),'permuted_MAE'].iloc[0]
                np.testing.assert_allclose(error,expected,atol=1e-12,rtol=0)
        check(target+' all selected bits and distributed control bits independently permuted five times',True)
        for r in patterns.loc[patterns.target_id.eq(target)].itertuples():
            encoded=occurrences.loc[occurrences.target_id.eq(target)&occurrences.bit.eq(r.bit)]
            train=encoded.loc[encoded.split.eq('train')]
            freq=train.groupby('raw_id').size().rename('n').reset_index().sort_values(['n','raw_id'],ascending=[False,True])
            dominant=encoded.loc[encoded.raw_id.eq(r.dominant_raw_id)]
            mask=X[:,r.bit]>0
            val_ids=set(dominant.loc[dominant.split.eq('validation'),'row_id'])
            dom_mask=np.array([i in val_ids for i in val.index])
            check(f'{target}/{r.bit} motif chosen on train and coverage recomputed',
                r.dominant_raw_id==int(freq.iloc[0].raw_id) and
                r.train_active==train.row_id.nunique() and r.train_dominant==int(freq.iloc[0].n) and
                r.validation_active==int(mask.sum()) and r.validation_inactive==int((~mask).sum()) and
                r.validation_dominant==int(dom_mask.sum()) and
                np.isclose(r.train_mapping_fraction,r.train_dominant/r.train_active) and
                np.isclose(r.validation_mapping_fraction,dom_mask.sum()/mask.sum()))
            rank=ranking.loc[ranking.target_id.eq(target)&ranking.bit.eq(r.bit)].iloc[0]
            actual=[r.delta_MAE,r.delta_SD,r.measured_median_active,r.measured_median_inactive,
                    r.predicted_median_active,r.predicted_median_inactive]
            expected=[rank.delta_MAE,rank.delta_SD,np.median(y[mask]),np.median(y[~mask]),
                      np.median(predicted[mask]),np.median(predicted[~mask])]
            np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0)
            check(f'{target}/{r.bit} displayed degradation and label medians recomputed',True)
    for r in illustrations:
        mol=Chem.MolFromSmiles(r['full_smiles'])
        extra=rdFingerprintGenerator.AdditionalOutput();extra.CollectBitInfoMap()
        gen.GetSparseCountFingerprint(mol,additionalOutput=extra)
        check(f"{r['target_id']}/{r['bit']} illustration matches a real training environment",
            p.loc[r['row_id'],'scaffold_split']=='train' and r['full_smiles']==p.loc[r['row_id'],'full_smiles'] and
            (r['center'],r['radius']) in extra.GetBitInfoMap()[r['raw_id']])
    notebook=nbformat.read(ROOT/'EDA.ipynb',as_version=4)
    cells=[c for c in notebook.cells if c.cell_type=='code' and 'run_chemistry()' in c.source]
    check('chemical analysis executed in notebook',len(cells)==1 and cells[0].execution_count is not None and
        any(o.output_type=='display_data' for o in cells[0].outputs) and
        not any(o.output_type=='error' for o in cells[0].outputs))
    text='\n'.join(c.source for c in notebook.cells)
    check('nonchemical attribution sections removed',
        'run_interpretation()' not in text and 'examples_table()' not in text and 'по путям деревьев' not in text)
    save_json(OUT/'verification.json',{'verified_at_utc':datetime.now(timezone.utc).isoformat(),'checks':checks,
        'summary_sha256':sha256(OUT/'summary.json'),'notebook_sha256':sha256(ROOT/'EDA.ipynb'),
        'final_baseline_sha256':sha256(STUDY_OUT/'final_baseline.json')})
    print(f'PASS: {len(checks)} chemistry permutation checks.')


if __name__=='__main__':main()
