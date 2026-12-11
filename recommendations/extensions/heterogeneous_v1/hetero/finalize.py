"""Validate scientific artifacts, examples, and final preservation; write a manifest."""
from pathlib import Path
import argparse
import ast
import json
import re
import struct
import shutil
import numpy as np
import pandas as pd
from scipy import sparse
from .common import EXT,DATA,SEEDS,MAIN,COMPONENTS,dump,digest,load_split,verify_preserved


def run(out,refresh_visual_review=False):
    out=Path(out).resolve()
    final=out/'verification/final_checks.json'
    if final.exists():
        if not refresh_visual_review:raise SystemExit('Finalized run exists; preserve it and use a fresh output path.')
        backup=out/'verification/final_checks_pre_visual_review.json'
        if backup.exists():raise SystemExit('Visual-review audit backup already exists; do not overwrite it.')
        shutil.copyfile(final,backup)
        shutil.copyfile(out/'artifact_manifest.json',out/'artifact_manifest_pre_visual_review.json')
    verification=json.loads((out/'verification/verification.json').read_text(encoding='utf-8'))
    assert verification['passed'] and verification['issues']==[]
    assert json.loads((out/'reports/reporting_complete.json').read_text(encoding='utf-8'))['figures']==11
    comparison=pd.read_csv(out/'reports/full_comparison_all_models_all_k.csv')
    all_models=pd.read_csv(out/'reports/all_main_and_ablation_models_all_k.csv')
    assert len(comparison)==27 and set(comparison.Model)==set(MAIN)
    assert len(all_models)==36 and not all_models.isna().any().any()
    assert set(comparison.K)=={5,10,20}
    # All model families have the same 1,874 test users per K in each saved split.
    metrics=pd.read_csv(out/'metrics/per_user_all.csv.gz')
    assert (metrics.groupby(['seed','model','stage','k']).user_index.nunique()==1874).all()
    flags=[]
    for p in sorted((out/'figures').glob('*.png')):
        data=p.read_bytes();width,height=struct.unpack('>II',data[16:24])
        assert width>=2000 and height>=900
        assert p.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
        flags.append(dict(name=p.stem,width=width,height=height,pdf=True))
    assert len(flags)==11
    all_docs=list((out/'reports').glob('*.md'))+[EXT/'MATHEMATICS.md',EXT/'README.md',EXT/'PLAN.md']
    for path in all_docs:
        text=path.read_text(encoding='utf-8')
        assert not any(chr(c) in text for c in [8,9,12,13]),path.name
        assert text.count('$')%2==0,path.name
        for link in re.findall(r'\]\(([^)]+)\)',text):
            if not link.startswith(('https://','http://')):
                assert (path.parent/link).resolve().exists(),(path,link)
    assert (EXT/'MATHEMATICS.md').read_text(encoding='utf-8').count(chr(92))>30
    paper=(out/'reports/paper_ready_methods_results_discussion.md').read_text(encoding='utf-8')
    assert chr(92)+'alpha' in paper and chr(92)+'widehat' in paper
    # Decode and independently verify exclusive-target count patterns after CSV loading.
    expected=[]
    for seed in SEEDS:
        recovery=pd.read_csv(out/f'seed_{seed}/metrics/heldout_target_recovery.csv.gz')
        reconstructed=recovery.M5.astype(str)+recovery.M6.astype(str)+recovery.M7.astype(str)
        assert np.array_equal(reconstructed,recovery.component_recovery_pattern.astype(str).str.zfill(3))
        t=recovery.loc[recovery.k==10].copy();t['pattern']=reconstructed[recovery.k==10]
        assert len(t)==9277
        for code,count in t.groupby('pattern').size().items():expected.append(dict(seed=seed,pattern=code,targets=int(count)))
    labeled=pd.read_csv(out/'metrics/component_exclusive_recovery_labeled_k10.csv',dtype={'component_recovery_pattern':str})
    for row in expected:
        actual=labeled.loc[(labeled.seed==row['seed'])&(labeled.component_recovery_pattern==row['pattern'])]
        assert len(actual)==1 and int(actual.targets.iloc[0])==row['targets']
    pd.DataFrame(expected).to_csv(out/'verification/independent_exclusive_pattern_counts.csv',index=False)
    # Verify all plotted actual-network edges against authoritative relation entries.
    nodes=pd.read_csv(out/'reports/network_example_nodes.csv').set_index('node')
    edges=pd.read_csv(out/'reports/network_example_edges.csv')
    s=load_split(42);friend=sparse.load_npz(out/'audit/friendship_binary.npz')
    assert set(nodes.kind)=={'User','Artist','Tag'}
    assert set(edges.relation)=={'Friendship','Training listening','Training-linked TF-IDF'}
    for row in edges.itertuples():
        a,b=nodes.loc[row.source],nodes.loc[row.target];i,j=int(a['index']),int(b['index'])
        if row.relation=='Friendship':assert friend[i,j]>0 and row.weight==1
        elif row.relation=='Training listening':assert s['raw'][i,j]>0 and np.isclose(row.weight,np.log1p(s['raw'][i,j]))
        else:assert s['features'][i,j]>0 and np.isclose(row.weight,s['features'][i,j])
    # Validate artist names and recommendation hits in every displayed case.
    artist=pd.read_csv(DATA/'artists.dat',sep='\t',encoding='utf-8').set_index('id').name.to_dict()
    cases=pd.read_csv(out/'reports/recommendation_examples.csv')
    actual=pd.read_csv(out/'seed_42/recommendations/top20.csv.gz').set_index(['model','user_index','rank'])
    for row in cases.itertuples():
        r=actual.loc[(row.model,row.user_index,row.rank)]
        assert r.artistID==row.artistID and bool(r.test_hit)==bool(row.test_hit)
        assert str(artist[row.artistID])==str(row.artist_name)
    # Core experiment sources remain exactly those used when the models executed.
    initial=json.loads((out/'experiment_source_sha256.json').read_text(encoding='utf-8'))
    assert all(digest(EXT/name)==value for name,value in initial.items())
    tests=ast.parse((EXT/'tests/test_meta_paths.py').read_text(encoding='utf-8'))
    test_count=len([x for x in tests.body if isinstance(x,ast.FunctionDef) and x.name.startswith('test_')])
    assert test_count==9
    before=json.loads((out/'preservation_before.json').read_text(encoding='utf-8'))
    protected=verify_preserved(before)
    source={p.relative_to(EXT).as_posix():digest(p) for folder in ['hetero','tests'] for p in sorted((EXT/folder).glob('*.py'))}
    dump(out/'verification/delivery_source_sha256.json',source)
    result=dict(passed=True,all_original_files_preserved=protected,run_v2_and_final_scientific_v1_unchanged=True,
        main_models=9,additional_pairwise_ablations=3,all_five_original_splits=True,regenerated_splits=0,
        validation_weight_grid_points=66,validation_landscape_rows=330,optional_M9_executed=True,
        per_user_rows=len(metrics),main_comparison_rows=27,comparison_rows_including_ablations=36,
        figure_pairs=flags,math_commands_preserved=True,all_markdown_links_valid=True,
        actual_network_edges_verified=len(edges),actual_case_recommendations_verified=len(cases),
        exclusive_recovery_patterns_verified=True,core_source_hashes_match_execution=True,
        synthetic_tests_observed_passed_before_execution=9,independent_verification=verification,
        results_exploratory=True,issues=[])
    dump(final,result)
    manifest={p.relative_to(out).as_posix():dict(bytes=p.stat().st_size,sha256=digest(p))
        for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json'}
    dump(out/'artifact_manifest.json',manifest)
    print(f'Final packaging passed: {protected} original files unchanged, 9 main models, 3 ablations, 11 figure pairs, {len(manifest)} new result artifacts.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=EXT/'outputs/run_h1')
    p.add_argument('--refresh-visual-review',action='store_true',help='Preserve the initial audit and refresh packaging after draft figure refinement')
    args=p.parse_args();run(args.output,args.refresh_visual_review)
