"""Staged, fully recorded validation selection. No test metrics are read here."""
from time import perf_counter
import json,gc
import numpy as np
import pandas as pd
from core import *
from analysis_support import random_baseline,target_ranks

def base(name):return {'type':'base','name':name}
class Search:
    def __init__(self,factory):
        self.f=factory;self.rel,self.counts,_=factory.target('validation')
        self.rows=[];self.nd=[];self.rr=[];self.recipes=[];self.selected={};self.start=perf_counter()
    def assess(self,family,recipe,score=None):
        begin=perf_counter()
        if score is None:score=self.f.score(recipe)
        rec=topk(score,self.f.ids,20);m=accuracy(rec,self.rel,self.counts,10)
        row={'seed':self.f.seed,'index':len(self.rows),'family':family,'validation_ndcg10':float(m['ndcg'].mean()),
             'validation_recall10':float(m['recall'].mean()),'seconds':perf_counter()-begin,'recipe':json.dumps(recipe,sort_keys=True)}
        self.rows.append(row);self.nd.append(m['ndcg']);self.rr.append(m['recall']);self.recipes.append(recipe)
        if len(self.rows)%100==0:print(f"Seed {self.f.seed}: {len(self.rows)} validation configurations, {perf_counter()-self.start:.1f}s",flush=True)
        return len(self.rows)-1
    def pick(self,indices):
        j=choose([self.rows[i]['validation_ndcg10'] for i in indices],[self.rows[i]['validation_recall10'] for i in indices])
        return indices[j]
    def standalone(self,name,recipes):
        ids=[self.assess(name,r) for r in recipes];best=self.pick(ids)
        self.selected[name]=self.recipes[best]
        print(f"Seed {self.f.seed}: {name} selected {self.recipes[best]}, val {self.rows[best]['validation_ndcg10']:.6f}",flush=True)
        return self.recipes[best],ids
    def mixture(self,name,components,fusion='score',parameters=(1,)):
        raw=np.array([self.f.score(r) for r in components]);ids=[]
        ranks=[rank_positions(x,self.f.ids) for x in raw] if fusion=='rrf' else None
        for parameter in parameters:
            if fusion=='score':c=np.array([power(x,parameter) for x in raw])
            else:c=np.array([np.divide(1,parameter+r,out=np.zeros_like(x),where=x>0) for x,r in zip(raw,ranks)])
            for w in GRID:
                recipe={'type':'hybrid','components':components,'fusion':fusion,'weights':w.tolist()}
                recipe['power' if fusion=='score' else 'c']=parameter
                # A per-user positive scalar does not affect ranking; avoid extra normalization passes during search.
                score=np.einsum('c,cui->ui',w,c,optimize=False)
                ids.append(self.assess(name,recipe,score))
            del c
        best=self.pick(ids);self.selected[name]=self.recipes[best]
        print(f"Seed {self.f.seed}: {name} val {self.rows[best]['validation_ndcg10']:.6f}",flush=True)
        del raw,ranks;gc.collect()
        return self.recipes[best],ids
    def conditional_user_folds(self):
        nd=np.array(self.nd);rr=np.array(self.rr)
        rng=np.random.default_rng(CONFIG['validation_user_resampling']['seed']+self.f.seed)
        order=rng.permutation(len(self.f.users));folds=np.array_split(order,5);rows=[]
        families=pd.DataFrame(self.rows).groupby('family').groups
        for family,indices in families.items():
            indices=np.asarray(indices)
            for fold,held in enumerate(folds):
                train=np.setdiff1d(np.arange(len(self.f.users)),held)
                j=choose(nd[indices][:,train].mean(axis=1),rr[indices][:,train].mean(axis=1));index=indices[j]
                rows.append({'seed':self.f.seed,'family':family,'fold':fold,'selected_index':int(index),'heldout_validation_users':len(held),
                    'heldout_validation_ndcg10':float(nd[index,held].mean()),'heldout_validation_recall10':float(rr[index,held].mean()),
                    'scope':'conditional on full-validation upstream components; not a full nested pipeline evaluation'})
        return pd.DataFrame(rows)
    def save(self):
        p=self.f.folder;pd.DataFrame(self.rows).to_csv(p/'validation_landscape.csv',index=False,float_format='%.17g')
        np.savez_compressed(p/'validation_user_metrics.npz',ndcg=np.array(self.nd),recall=np.array(self.rr),user_indices=self.f.users)
        self.conditional_user_folds().to_csv(p/'conditional_validation_user_folds.csv',index=False,float_format='%.17g')
        dump(p/'selected_models.json',self.selected)
        dump(p/'selection_complete.json',{'completed_at_utc':timestamp(),'validation_configurations':len(self.rows),'test_used':False,
            'configuration_sha256':digest(O/'preregistered_configuration.json'),'selected_models_sha256':digest(p/'selected_models.json')})

def run_seed(seed):
    folder=O/f'seed_{seed}';folder.mkdir(exist_ok=True)
    if (folder/'selection_complete.json').exists():
        print('Reusing completed validation seed',seed,flush=True);return
    f=Factory(seed)
    random_baseline(f,'validation')
    print(f'Seed {seed}: 100 uniform-random validation repetitions and analytical expectations completed',flush=True)
    search=Search(f)
    # Baseline validation reproduction and diagnostics do not inspect test labels.
    baseline=[];rankrows=[];ceilingrows=[]
    for name in ['M1','M2','M3','M4','M5','M6','M7','M8','M9']:
        score=f.score(base(name));index=search.assess('original_reference',base(name),score)
        rr,cc=target_ranks(score,f,'validation',name);rankrows.append(rr);ceilingrows.append(cc)
        baseline.append({'model':name,**{k:search.rows[index][k] for k in ['validation_ndcg10','validation_recall10']}})
    pd.DataFrame(baseline).to_csv(folder/'original_validation_reproduction.csv',index=False,float_format='%.17g')
    pd.concat(rankrows,ignore_index=True).to_csv(folder/'original_validation_target_ranks.csv.gz',index=False,float_format='%.17g')
    pd.concat(ceilingrows,ignore_index=True).to_csv(folder/'original_validation_oracle_ceilings.csv.gz',index=False,float_format='%.17g')
    del rankrows,ceilingrows,score
    # Original validation-only locality trend can now be extended on the preregistered grid.
    ppr,_=search.standalone('PPR_TUNED',[{'type':'ppr','r':r} for r in CONFIG['ppr_restart']])
    local,_=search.standalone('LOCAL_TUNED',[{'type':'local','weights':w.tolist()} for w in GRID])
    degree,_=search.standalone('DEGREE_TUNED',[{'type':'degree','lambda':x} for x in CONFIG['degree_lambda']])
    choices=[base('M5'),ppr,local,degree]
    ids=[search.assess('collaborative_formulation_choice',r) for r in choices]
    collab=choices[choose([search.rows[i]['validation_ndcg10'] for i in ids],[search.rows[i]['validation_recall10'] for i in ids])]
    search.selected['COLLABORATIVE_BEST']=collab
    cosine,_=search.standalone('COSINE_TUNED',[{'type':'cosine','neighbors':k} for k in CONFIG['cosine_neighbors']])
    semantic,_=search.standalone('SEMANTIC_TUNED',[{'type':'semantic_mix','eta':eta,'diffusion':base('M7'),'cosine':cosine} for eta in CONFIG['semantic_eta']])
    original=[base(m) for m in ['M5','M6','M7']]
    cal,calids=search.mixture('H_CALIBRATED',original,'score',CONFIG['shared_power'])
    rrf,rrfids=search.mixture('H_RRF',original,'rrf',CONFIG['rrf_c'])
    hbase,hbaseids=search.mixture('H_RESELECTED_BASE',original,'score',[1])
    form=search.recipes[search.pick([search.pick(calids),search.pick(rrfids),search.pick(hbaseids)])]
    social,_=search.standalone('SOCIAL_TUNED',[{'type':'social','delta':d,'tau':tau} for d in CONFIG['social_delta'] for tau in CONFIG['social_tau']])
    spectral,spids=search.standalone('SPECTRAL_TUNED',[{'type':'spectral','form':form,'dimension':d} for form in CONFIG['spectral_formulations'] for d in CONFIG['spectral_dimensions']])
    # Individual replacements isolate conditional changes relative to the original channels.
    hc,hcids=search.mixture('H_COLLAB_ONLY',[collab,base('M6'),base('M7')],'score',[1])
    hs,hsids=search.mixture('H_SEMANTIC_ONLY',[base('M5'),base('M6'),semantic],'score',[1])
    hf,hfids=search.mixture('H_SOCIAL_ONLY',[base('M5'),social,base('M7')],'score',[1])
    parameter=form.get('power',form.get('c'))
    network,networkids=search.mixture('H_NETWORK',[collab,base('M6'),semantic],form['fusion'],[parameter])
    improved,improvedids=search.mixture('H_NETWORK_SOCIAL',[collab,social,semantic],form['fusion'],[parameter])
    # A preregistered one-dimensional late blend, not a multiplied four-source search.
    candidates=[search.pick(hbaseids),search.pick(calids),search.pick(rrfids),search.pick(hcids),search.pick(hsids),search.pick(hfids),search.pick(networkids),search.pick(improvedids)]
    current=search.recipes[search.pick(candidates)]
    late,lateids=search.standalone('H_SPECTRAL_BLEND',[{'type':'late_spectral','hybrid':current,'spectral':spectral,'omega':w} for w in CONFIG['spectral_late_weight']])
    candidates.append(search.pick(lateids));finalindex=search.pick(candidates)
    search.selected['FINAL_HYBRID']=search.recipes[finalindex]
    search.selected['FINAL_HYBRID_VALIDATION_INDEX']=int(finalindex)
    search.save()
    print(f"Seed {seed}: VALIDATION COMMITTED ({len(search.rows)} configurations); final NDCG {search.rows[finalindex]['validation_ndcg10']:.6f}; no test evaluation",flush=True)

def run():
    assert (O/'verification/unit_tests.json').exists(),'Run numerical tests first'
    for seed in CONFIG['seeds']:run_seed(seed)
    records=[json.loads((O/f'seed_{s}/selection_complete.json').read_text()) for s in CONFIG['seeds']]
    dump(O/'ALL_VALIDATION_SELECTIONS_LOCKED.json',{'locked_at_utc':timestamp(),'seeds':CONFIG['seeds'],
      'selection_file_hashes':{str(s):digest(O/f'seed_{s}/selected_models.json') for s in CONFIG['seeds']},
      'configuration_sha256':digest(O/'preregistered_configuration.json'),'new_test_results_before_lock':False})
    print('ALL FIVE VALIDATION SELECTIONS LOCKED; test phase is now authorized by the recorded protocol.',flush=True)

if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):run()
