"""Real-graph operator verification, with no relevance metrics or model selection."""
from core import *
def run():
    f=Factory(42);checks={};details={}
    inv=np.divide(1,f.da,out=np.zeros_like(f.da),where=f.da>0)
    independently=(f.R@sparse.diags(inv)@f.B.T).toarray()
    err=float(np.abs(independently-f.T).max());checks['real_graph_lambda1_equals_RCR']=err<1e-12;details['lambda1_operator_max_error']=err
    p3=f.path(3)[f.users]
    for r in [.99,.9999]:
        a=1-r;K=np.eye(len(f.du))-a*a*f.S
        X=linalg.cho_solve(linalg.cho_factor(K,lower=True,check_finite=False),f.S,check_finite=False)
        J=X*np.sqrt(f.du)[None,:]/np.sqrt(f.du)[:,None]
        score=np.asarray(J[f.users]@f.Rdest);score[~f.reachable]=0
        diff=score-p3;bound=a*a/(1-a*a)
        details[f'limit_r_{r}']={'max_entry_difference':float(np.abs(diff).max()),'max_row_L1_difference':float(np.abs(diff).sum(axis=1).max()),'theoretical_row_L1_bound':bound}
        checks[f'real_scaled_limit_{r}']=np.abs(diff).sum(axis=1).max()<=bound+1e-12 and diff.min()>-1e-12
        if r==.99:
            V=linalg.cho_solve(linalg.cho_factor(K,lower=True,check_finite=False),np.eye(len(f.du)),check_finite=False)
            H=r*V*np.sqrt(f.du)[None,:]/np.sqrt(f.du)[:,None]
            unscaled=a*np.asarray(H[f.users]@f.Rdest)
            mask=(~f.seen)&f.reachable
            directerr=float(np.abs(unscaled[mask]/(r*a**3)-score[mask]).max())
            checks['real_exact_unseen_scaling']=directerr<1e-10;details['real_scaled_unscaled_max_error']=directerr
    checks['social_boundary_reproduction']=np.allclose(f.social(0,0),f.score({'type':'base','name':'M6'}),atol=1e-13)
    for form in ['normalized','log']:
        data=np.load(f.folder/f'cache/spectral_{form}_factors.npz');U=data['U'];eig=data['eigenvalues']
        gram=f.S if form=='normalized' else (f.B@f.B.T).toarray()
        residual=float(np.linalg.norm(gram@U-U*eig[None,:])/np.linalg.norm(gram))
        orth=float(np.abs(U.T@U-np.eye(128)).max())
        checks['spectral_'+form]=residual<1e-10 and orth<1e-10
        details['spectral_'+form]={'relative_residual':residual,'orthogonality_error':orth}
    assert all(checks.values()),checks
    dump(O/'verification/real_graph_operator_checks.json',{'passed':True,'checks':checks,'details':details,'no_test_or_validation_outcome_evaluations':True,'recorded_at_utc':timestamp()})
    print(json.dumps({'passed':True,'checks':checks,'details':details},default=lambda x:x.item()),flush=True)
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):run()
