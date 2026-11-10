"""Build labels from complete source structures, independently of feature ablations."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from affinity_eda import ROOT, save_json, sha256

DATA = ROOT/'data/multisource_v5'
BENCHMARK = DATA/'benchmark'
OUT = ROOT/'results/full_structure_data'
SOURCE_CACHE = ROOT/'data/multisource_v4'
SOURCES = ['ChEMBL', 'BindingDB', 'DrugCentral']
POLICY = {'version': 5, 'identity': 'canonical isomeric SMILES of every recorded component',
          'within_source_max_range': 2, 'minimum_pairs': 300, 'minimum_train': 100,
          'minimum_validation': 10, 'minimum_test': 10, 'seed': 42,
          'split': 'Union of all nonempty component Murcko scaffolds; all-ringless structures share ACYCLIC; hash allocation 80/10/10.'}


def source_paths():
    return [ROOT/'data/raw/activities.parquet',ROOT/'data/raw/assays.json',ROOT/'data/raw/targets.json',
            ROOT/'data/processed/target_components.csv',SOURCE_CACHE/'proteins.parquet',
            SOURCE_CACHE/'bindingdb_observations_unchecked.parquet',SOURCE_CACHE/'drugcentral_observations_unchecked.parquet']


def read_observations():
    raw = pd.read_parquet(ROOT/'data/raw/activities.parquet')
    assays = pd.DataFrame(json.loads((ROOT/'data/raw/assays.json').read_text()))
    targets = pd.DataFrame(json.loads((ROOT/'data/raw/targets.json').read_text()))
    components = pd.read_csv(ROOT/'data/processed/target_components.csv')
    counts = components.groupby('target_chembl_id').size()
    accessions = components.loc[components.target_chembl_id.isin(counts[counts.eq(1)].index)].set_index('target_chembl_id').accession
    value = pd.to_numeric(raw.standard_value,errors='coerce')
    variants = set(assays.loc[assays.variant_sequence.notna(),'assay_chembl_id'])
    keep = (raw.standard_type.eq('Ki') & raw.assay_type.eq('B') & raw.standard_relation.eq('=') &
            raw.standard_units.eq('nM') & np.isfinite(value) & value.gt(0) &
            raw.data_validity_comment.fillna('').isin(['','Manually validated']) & raw.standard_flag.eq(1) &
            raw.potential_duplicate.eq(0) & raw.target_tax_id.astype(str).eq('9606') &
            raw.target_chembl_id.map(targets.set_index('target_chembl_id').target_type).eq('SINGLE PROTEIN') &
            raw.assay_chembl_id.map(assays.set_index('assay_chembl_id').confidence_score).eq(9) &
            raw.assay_variant_mutation.isna() & ~raw.assay_chembl_id.isin(variants))
    work = raw.loc[keep].copy()
    chembl = pd.DataFrame({'source':'ChEMBL','provider':'ChEMBL_37','upstream_source':'ChEMBL',
        'source_record_id':'CHEMBL_ACTIVITY_'+work.activity_id.astype(str),'source_study_id':work.document_chembl_id,
        'source_smiles':work.canonical_smiles,'target_id':work.target_chembl_id.map(accessions),
        'target_name':work.target_pref_name,'endpoint':'pKi','label':9-np.log10(value.loc[keep]),'protein_sequence':''})
    native = [pd.read_parquet(SOURCE_CACHE/(n+'_observations_unchecked.parquet')) for n in ['bindingdb','drugcentral']]
    obs = pd.concat([chembl,*native],ignore_index=True)
    proteins = pd.read_parquet(SOURCE_CACHE/'proteins.parquet')
    human = proteins.loc[proteins['Organism (ID)'].eq(9606)].set_index('Entry').Sequence.to_dict()
    obs = obs.loc[obs.endpoint.eq('pKi') & obs.target_id.isin(human) & np.isfinite(obs.label) &
                  ~obs.upstream_source.fillna('').str.contains('PubChem',case=False)].copy()
    bdb = obs.source.eq('BindingDB')
    matches = obs.loc[bdb].apply(lambda r:isinstance(r.protein_sequence,str) and len(r.protein_sequence)>=50
                               and r.protein_sequence in human[r.target_id],axis=1)
    obs = obs.drop(index=matches.index[~matches]).reset_index(drop=True)
    assert not obs.duplicated(['source','source_record_id','endpoint']).any()
    return obs


def canonical_full(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles,str) and smiles else None
    if mol is None or not mol.GetNumAtoms():
        return None
    return Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)


def aggregate(obs):
    keys = ['compound_id','target_id','endpoint']
    estimates = obs.groupby(keys+['source'],sort=True).agg(label=('label','median'),
        within_source_range=('label',lambda x:x.max()-x.min()),source_records=('source_record_id','nunique'),
        source_record_ids=('source_record_id',lambda x:sorted(set(x))),target_name=('target_name','first')).reset_index()
    conflicts = estimates.loc[estimates.within_source_range.gt(2)].copy()
    estimates = estimates.loc[estimates.within_source_range.le(2)].copy()
    estimates['priority'] = estimates.source.map({s:i for i,s in enumerate(SOURCES)})
    evidence = estimates.groupby(keys).agg(sources=('source',lambda x:sorted(set(x))),source_count=('source','nunique'),
        between_source_min=('label','min'),between_source_max=('label','max')).reset_index()
    pairs = estimates.sort_values(['priority',*keys]).drop_duplicates(keys).merge(evidence,on=keys,validate='one_to_one')
    pairs['cross_source_range'] = pairs.between_source_max-pairs.between_source_min
    cross = pairs.loc[pairs.cross_source_range.gt(2)].copy()
    pairs = pairs.loc[pairs.source.eq('ChEMBL')|pairs.cross_source_range.le(2)].sort_values(keys).reset_index(drop=True)
    return pairs,estimates,conflicts,cross


def scaffold_groups(structures):
    # No representative component is selected here. Each recorded ring scaffold
    # must belong to one partition, even when it co-occurs with another scaffold.
    parent = {}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    keys=[]
    for smiles in structures.full_smiles:
        mol=Chem.MolFromSmiles(smiles)
        scaffold=MurckoScaffold.GetScaffoldForMol(mol)
        # Murcko atom deletion can leave an unsanitizable aromatic subgraph;
        # it is only a grouping key, never a new chemical input molecule.
        fragments=Chem.GetMolFrags(scaffold,asMols=True,sanitizeFrags=False)
        names=sorted(set(Chem.MolToSmiles(m,isomericSmiles=False) for m in fragments)) or ['ACYCLIC']
        keys.append(names)
        for name in names: union(names[0],name)
    groups=[find(names[0]) for names in keys]
    structures['scaffold_keys']=keys
    structures['scaffold']=groups
    def split(key):
        x=int(hashlib.sha256(f"{POLICY['seed']}|{key}".encode()).hexdigest()[:16],16)/16**16
        return 'train' if x<.8 else ('validation' if x<.9 else 'test')
    structures['scaffold_split']=structures.scaffold.map(split)
    return structures


def selected_component(full_smiles):
    """Experimental representation only: never called by label aggregation."""
    fragments=Chem.GetMolFrags(Chem.MolFromSmiles(full_smiles),asMols=True)
    candidates=[m for m in fragments if any(a.GetAtomicNum()==6 for a in m.GetAtoms())] or list(fragments)
    selected=sorted(candidates,key=lambda m:(-m.GetNumHeavyAtoms(),Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)))[0]
    return Chem.MolToSmiles(selected,canonical=True,isomericSmiles=True)


def prepare():
    DATA.mkdir(parents=True,exist_ok=True); BENCHMARK.mkdir(exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
    marker=OUT/'preparation.json'
    signature={'policy':POLICY,'implementation':sha256(Path(__file__)),
               'inputs':{str(p.relative_to(ROOT)):sha256(p) for p in source_paths()}}
    if marker.exists():
        prior=json.loads(marker.read_text())
        if prior['signature']==signature and all((DATA/n).exists() and sha256(DATA/n)==h for n,h in prior['outputs'].items()):
            return prior
    obs=read_observations()
    mapping={}
    for i,s in enumerate(obs.source_smiles.dropna().unique(),1):
        mapping[s]=canonical_full(s)
        if i%40000==0: print('Canonical full structures:',i,flush=True)
    obs['full_smiles']=obs.source_smiles.map(mapping)
    invalid=int(obs.full_smiles.isna().sum());obs=obs.loc[obs.full_smiles.notna()].copy()
    obs['compound_id']=obs.full_smiles.map(lambda s:'FULL_'+hashlib.sha256(s.encode()).hexdigest()[:20])
    pairs,estimates,conflicts,cross=aggregate(obs)
    structures=obs[['compound_id','full_smiles']].drop_duplicates().sort_values('compound_id').reset_index(drop=True)
    assert not structures.compound_id.duplicated().any()
    structures=structures.loc[structures.compound_id.isin(pairs.compound_id)].reset_index(drop=True)
    structures=scaffold_groups(structures)
    pairs=pairs.merge(structures,on='compound_id',validate='many_to_one')
    sizes=pd.crosstab(pairs.target_id,pairs.scaffold_split).reindex(columns=['train','validation','test'],fill_value=0)
    sizes['total']=sizes.sum(axis=1)
    sizes['eligible']=(sizes.total.ge(300)&sizes.train.ge(100)&sizes.validation.ge(10)&sizes.test.ge(10))
    pairs['benchmark_target']=pairs.target_id.isin(sizes.index[sizes.eligible])
    # Full structures and labels are now frozen, before any component selection.
    for name,frame in [('observations',obs),('pairs',pairs),('structures',structures),('source_estimates',estimates),
                       ('within_source_conflicts',conflicts),('cross_source_conflicts',cross)]:
        frame.to_parquet(DATA/(name+'.parquet'),index=False)
    sizes.to_csv(OUT/'target_counts.csv')
    benchmark=pairs.loc[pairs.benchmark_target].copy().reset_index(drop=True)
    features=structures.loc[structures.compound_id.isin(benchmark.compound_id)].copy().reset_index(drop=True)
    features['feature_index']=np.arange(len(features))
    features['parent_smiles']=features.full_smiles.map(selected_component)
    features['has_extra_components']=features.full_smiles.str.contains('.',regex=False)
    # Full-structure groups must also prevent exact selected inputs from leaking
    # between partitions in this feature ablation. Fail visibly rather than hide it.
    if features.groupby('parent_smiles').scaffold_split.nunique().max()>1:
        raise ValueError('Selected-component identity crosses the full-scaffold split; revise grouping before training')
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    matrices={name:np.zeros((len(features),2048),dtype=np.uint8) for name in ['full','parent']}
    for i,row in enumerate(features.itertuples()):
        for name in matrices:
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(Chem.MolFromSmiles(getattr(row,name+'_smiles'))),matrices[name][i])
        if (i+1)%40000==0: print('Full/experimental fingerprints:',i+1,flush=True)
    features['fingerprint_changed']=np.any(matrices['full']!=matrices['parent'],axis=1)
    benchmark=benchmark.merge(features[['compound_id','feature_index','parent_smiles','has_extra_components','fingerprint_changed']],
                              on='compound_id',validate='many_to_one')
    benchmark.to_parquet(BENCHMARK/'pairs.parquet',index=False);features.to_parquet(BENCHMARK/'structures.parquet',index=False)
    np.savez_compressed(BENCHMARK/'fingerprints.npz',**matrices,compound_ids=features.compound_id.to_numpy(dtype=str))
    coverage=[]
    for source in SOURCES:
        coverage.append({'source':source,'observations':int(obs.source.eq(source).sum()),
                         'curated_pairs':int(pairs.source.eq(source).sum()),'benchmark_pairs':int(benchmark.source.eq(source).sum())})
    pd.DataFrame(coverage).to_csv(OUT/'source_coverage.csv',index=False)
    result={'signature':signature,'invalid_structure_observations':invalid,'observations':len(obs),'curated_pairs':len(pairs),
            'benchmark_pairs':len(benchmark),'targets':int(benchmark.target_id.nunique()),'source_coverage':coverage,
            'split_pairs':benchmark.scaffold_split.value_counts().to_dict(),
            'outputs':{str(p.relative_to(DATA)):sha256(p) for p in sorted(DATA.rglob('*')) if p.is_file()}}
    save_json(marker,result)
    print('Full-structure benchmark:',len(benchmark),'pairs;',result['targets'],'targets',flush=True)
    return result


if __name__=='__main__':
    prepare()
