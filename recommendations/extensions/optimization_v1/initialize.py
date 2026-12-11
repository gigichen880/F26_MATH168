from pathlib import Path
import json,hashlib,shutil,datetime
E=Path(__file__).resolve().parent;REC=E.parents[1];ROOT=REC.parents[1]
O=E/'outputs/run_o1';O.mkdir(parents=True,exist_ok=True)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')
config={
 'study':'Exploratory optimization extension; prior test data already inspected',
 'seeds':[42,43,44,45,46],'k':[5,10,20],'users':1874,
 'selection':{'primary':'validation macro NDCG@10','secondary':'validation macro Recall@10','numerical_tie_tolerance':1e-12,'remaining_ties':'predefined enumeration order; prefer unchanged/simpler boundary where listed'},
 'test_barrier':'all five validation selections must be committed and hashed before any new test scoring',
 'ppr_restart':[.10,.15,.20,.30,.40,.50,.60,.70,.80,.90,.95,.99],
 'local_simplex_step':.1,'hybrid_simplex_step':.1,
 'degree_lambda':[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1],
 'shared_power':[1,.5,.75,1.5,2],'rrf_c':[5,10,20,60],
 'cosine_neighbors':[50,100,200,500],'semantic_eta':[1,.9,.8,.7,.6,.5,.4,.3,.2,.1,0],
 'social_delta':[0,.5,1,2],'social_epsilon':.001,'social_tau':[0,10],
 'spectral_dimensions':[8,16,32,64,128],'spectral_formulations':['normalized','log'],
 'spectral_late_weight':[0,.1,.2,.3,.4,.5],
 'component_specific_power':'deferred: shared calibration only to bound multiplicative search complexity',
 'implicit_matrix_factorization':'not run: optional benchmark omitted to keep focus on specified interpretable operators',
 'random_repetitions':100,'random_seed_entropy':2026120301,
 'bootstrap_replicates':5000,'bootstrap_seed':2026120302,
 'preference_groups':'training log-weight Herfindahl concentration; within-split tertiles',
 'validation_user_resampling':{'folds':5,'seed':2026120303,'scope':'conditional within-family parameter stability; upstream staged components held fixed; not full nested pipeline refitting or independent validation'},
 'catalog_expansion':{'catalogs':['common','training_active','full_original'],'parameters':'transfer parameters and weights selected on common validation; recompute eligible normalization; no expanded-catalog tuning'},
 'stages':['PPR','finite_order','degree_sensitive','cosine','semantic_mixture','shared_power_hybrid','rank_fusion_hybrid','social_reliability','spectral',
           'individual_collaborative_replacement','individual_semantic_replacement','individual_social_replacement','cumulative_collaborative_semantic','cumulative_social','late_spectral','final_validation_choice'],
 'final_rule':'per split, choose among predeclared global hybrid stage candidates by validation NDCG, Recall, then enumeration order, before test',
 'fusion_transfer':'choose score power or RRF form on original channels; reuse selected form when replacing channels, retuning only 66 global weights',
 'zero_scores':'preserved; clip negative spectral reconstructions to zero; no popularity fallback',
 'no_refit_on_validation':True,'threads':4}
config_path=O/'preregistered_configuration.json'
if config_path.exists():
    assert json.loads(config_path.read_text())==config
else:
    dump(config_path,config)
    dump(O/'preregistration_record.json',{'recorded_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'configuration_sha256':sha(config_path),'new_test_results_exist':False})
snapshot=O/'protected_sources_before.json'
if not snapshot.exists():
    protected=[p for p in REC.rglob('*') if p.is_file() and not p.is_relative_to(E)]
    protected += [p for p in REC.parent.iterdir() if p.is_file()]
    for name in ['math168_presentation_handoff','math168_presentation_handoff.zip','math168_presentation_handoff.zip.sha256']:
        p=ROOT/name
        if p.is_dir():protected += [f for f in p.rglob('*') if f.is_file()]
        elif p.exists():protected.append(p)
    dump(snapshot,{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(set(protected))})
dump(O/'environment.json',{'python':__import__('sys').version,'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'disk_free_bytes':shutil.disk_usage(str(ROOT)).free})
print('Configuration committed before validation/test. Protected files:',len(json.loads(snapshot.read_text())),flush=True)
