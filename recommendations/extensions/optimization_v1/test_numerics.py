from itertools import permutations
from time import perf_counter
from core import *
from analysis_support import random_expectations,oracle

def run():
    checks={}
    def check(name,value):checks[name]=bool(value);assert value,name
    scores=np.array([[1.,1.,0.,2.],[0.,0.,0.,0.]])
    r=topk(scores,np.array([10,20,30,40]),5)
    check('deterministic_ties_short_empty',np.array_equal(r[0],[3,0,1,-1,-1]) and (r[1]==-1).all())
    rel=np.zeros((1,5),bool);rel[0,[0,3]]=1;counts=np.array([3])
    vals=[]
    for rec in permutations(range(5),3):vals.append(accuracy(np.array([rec]),rel,counts,3))
    e=random_expectations(np.array([5]),counts,np.array([2]),3)
    for name in ['precision','recall','hit_rate','ndcg']:check('random_exact_enumeration_'+name,abs(np.mean([v[name][0] for v in vals])-e[name][0])<1e-14)
    e0=random_expectations(np.array([0,4]),np.array([3,0]),np.array([0,0]),10)
    check('random_empty_sets',all(np.isfinite(x).all() and (x==0).all() for x in e0.values()))
    m=accuracy(np.full((1,20),-1),np.zeros((1,0),bool),np.array([0]),10)
    check('metric_empty_catalog',all(v[0]==0 for v in m.values()))
    b=np.array([[2.,1.,0.,0.],[1.,3.,1.,0.],[0.,1.,2.,1.]])
    du=b.sum(axis=1);da=b.sum(axis=0);R=b/du[:,None];C=b.T/da[:,None];T=R@C
    L=b.T@np.diag(1/du)@b
    check('degree_lambda1_identity',np.allclose(R@np.diag(1/da)@L,R@C@R))
    Z=b/np.sqrt(du[:,None]*da[None,:]);S=Z@Z.T
    for restart in [.1,.3,.9,.99]:
        a=1-restart;K=np.eye(3)-a*a*S
        h=np.linalg.solve(K,np.eye(3))*np.sqrt(du)[None,:]/np.sqrt(du)[:,None]
        direct=restart*a*h@R
        scaled=np.linalg.solve(K,S)*np.sqrt(du)[None,:]/np.sqrt(du)[:,None]@R
        unseen=b==0
        check('scaled_exact_'+str(restart),np.allclose(direct[unseen]/(restart*a**3),scaled[unseen],atol=1e-12))
        check('positive_definite_'+str(restart),np.linalg.eigvalsh(K).min()>=restart*(2-restart)-1e-12)
    a=1e-5;lim=np.linalg.solve(np.eye(3)-a*a*S,S)*np.sqrt(du)[None,:]/np.sqrt(du)[:,None]@R
    check('high_restart_limit',np.abs(lim-T@R).max()<1e-9)
    U=np.linalg.eigh(S)[1];reconstruction=np.sqrt(du)[:,None]*(U@(U.T@(b/np.sqrt(du)[:,None])))
    check('spectral_full_rank_identity',np.allclose(reconstruction,b))
    component=np.array([[[1.,0.],[0.,0.]],[[0.,1.],[0.,1.]],[[0.,0.],[1.,0.]]])
    check('missing_positive_weight_abstention',not fuse(component,[1,0,0])[1].any())
    check('missing_weight_redistribution',np.allclose(fuse(component,[.5,.5,0])[1],[0,1]))
    check('power_zero_support',np.array_equal(power(component[0],.5)>0,component[0]>0))
    check('grid_66',len(GRID)==66 and np.allclose(GRID.sum(axis=1),1))
    check('recall_secondary_selection',choose([.5,.5,.4],[.1,.2,.9])==1)
    lists=np.array([[0,1,-1],[1,2,-1],[-1,-1,-1],[-1,-1,-1]])
    brute=[]
    for i in range(4):
        for j in range(i+1,4):
            x=set(lists[i]);y=set(lists[j]);x.discard(-1);y.discard(-1)
            brute.append(1-len(x&y)/len(x|y) if x|y else 0)
    check('exact_sparse_jaccard_empty_conventions',abs(diversity(lists,3,3)[0]-np.mean(brute))<1e-14)
    r,n=oracle(np.array([2]),np.array([5]),10)
    check('oracle_all_original_targets',r[0]==.4 and n[0]<1)
    dump(O/'verification/unit_tests.json',{'passed':True,'checks':checks,'count':len(checks),'recorded_at_utc':timestamp()})
    print('Numerical checks passed:',len(checks),flush=True)
    # Actual-data validation reproduction and timing, never test outcomes.
    begin=perf_counter();f=Factory(42);rel,counts,_=f.target('validation')
    checkscore=f.score({'type':'base','name':'M5'})
    elapsed=perf_counter();rec=topk(checkscore,f.ids);metrics=accuracy(rec,rel,counts,10)
    saved=pd.read_csv(OLD/'outputs/run_h1/metrics/per_seed_all.csv')
    expected=saved[(saved.seed==42)&(saved.stage=='validation')&(saved.model=='M5')&(saved.k==10)].ndcg.iloc[0]
    assert abs(metrics['ndcg'].mean()-expected)<1e-12
    dump(O/'verification/actual_validation_smoke.json',{'seed':42,'reproduced_M5_validation_ndcg':float(metrics['ndcg'].mean()),
      'ranking_seconds':perf_counter()-elapsed,'preparation_seconds':elapsed-begin,'no_test_metrics':True})
    print('Actual validation reproduced; rank seconds',perf_counter()-elapsed,flush=True)

if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):run()
