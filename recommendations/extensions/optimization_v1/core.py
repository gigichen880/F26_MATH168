"""Exact operators, score normalization and frozen-catalog evaluation primitives."""
from pathlib import Path
import os,sys,json,hashlib,datetime
sys.dont_write_bytecode=True
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[name]='4'
E=Path(__file__).resolve().parent;REC=E.parents[1];OLD=REC/'extensions/heterogeneous_v1'
sys.path.insert(0,str(REC));sys.path.insert(0,str(OLD))
import numpy as np
import pandas as pd
from scipy import sparse,linalg
from scipy.sparse.csgraph import connected_components
from hetero.common import load_split,friend_group
from hetero.models import transitions,weight_grid
from src.content_based import cosine_neighbors,truncate_neighbors

O=E/'outputs/run_o1';CONFIG=json.loads((O/'preregistered_configuration.json').read_text())
GRID=weight_grid();KS=[5,10,20]
def timestamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def l1(score,seen=None):
    f=np.array(score,dtype=float,copy=True)
    f[~np.isfinite(f)|(f<=0)]=0
    if seen is not None:f[seen]=0
    mass=f.sum(axis=1)
    np.divide(f,mass[:,None],out=f,where=mass[:,None]>0)
    return f
def fuse(components,weights):
    score=np.einsum('c,cui->ui',np.asarray(weights),np.asarray(components),optimize=False)
    # Equivalent ranking to availability-adjusted weights; unavailable rows are zero.
    mass=score.sum(axis=1);np.divide(score,mass[:,None],out=score,where=mass[:,None]>0)
    return score
def power(score,p):
    return score if p==1 else l1(np.power(score,p))
def rank_positions(score,ids):
    assert np.all(np.diff(ids)>0)
    order=np.argsort(-score,axis=1,kind='stable')
    ranks=np.empty_like(order,dtype=np.int32)
    np.put_along_axis(ranks,order,np.arange(1,score.shape[1]+1)[None,:],axis=1)
    ranks[score<=0]=0
    return ranks
def topk(score,ids,k=20):
    n,m=score.shape;take=min(k,m)
    result=np.full((n,k),-1,np.int32)
    if not take:return result
    work=np.where(np.isfinite(score)&(score>0),score,-np.inf)
    part=np.argpartition(work,m-take,axis=1)[:,-take:]
    val=np.take_along_axis(work,part,axis=1);cut=val.min(axis=1)
    boundary=(np.sum(work==cut[:,None],axis=1)>np.sum(val==cut[:,None],axis=1))&np.isfinite(cut)
    for u in np.flatnonzero(boundary):
        possible=np.flatnonzero(work[u]>=cut[u])
        part[u]=possible[np.lexsort((ids[possible],-work[u,possible]))[:take]]
    val=np.take_along_axis(work,part,axis=1)
    order=np.lexsort((ids[part],-val),axis=1);ranked=np.take_along_axis(part,order,axis=1)
    ranked[np.take_along_axis(work,ranked,axis=1)==-np.inf]=-1
    result[:,:take]=ranked
    return result
def accuracy(recs,relevance,counts,k=10):
    r=recs[:,:k];valid=r>=0
    hits=(relevance[np.arange(len(r))[:,None],np.maximum(r,0)]&valid) if relevance.shape[1] else np.zeros_like(valid)
    nh=hits.sum(axis=1);discount=1/np.log2(np.arange(2,k+2));ideal=np.r_[0,np.cumsum(discount)][np.minimum(k,counts)]
    return {'precision':nh/k,'recall':np.divide(nh,counts,out=np.zeros(len(r)),where=counts>0),
      'hit_rate':(nh>0).astype(float),'ndcg':np.divide((hits*discount).sum(axis=1),ideal,out=np.zeros(len(r)),where=ideal>0),
      'hits':nh,'returned':valid.sum(axis=1)}
def choose(ndcg,recall):
    ndcg=np.asarray(ndcg);recall=np.asarray(recall)
    ids=np.flatnonzero(ndcg>=ndcg.max()-1e-12)
    return int(ids[np.flatnonzero(recall[ids]>=recall[ids].max()-1e-12)[0]])
def diversity(recs,k,catalog_size):
    n=len(recs);r=recs[:,:k];valid=r>=0;size=valid.sum(axis=1)
    a=sparse.csr_matrix((np.ones(valid.sum(),np.int16),(np.repeat(np.arange(n),k)[valid.ravel()],r[valid])),shape=(n,catalog_size))
    q=(a@a.T).tocoo();off=q.row!=q.col
    row,col,inter=q.row[off],q.col[off],q.data[off]
    sim=inter/(size[row]+size[col]-inter)
    sums=np.bincount(row,weights=sim,minlength=n)
    empty=size==0;sums[empty]+=int(empty.sum())-1
    user=1-sums/(n-1) if n>1 else np.zeros(n)
    return float(user.mean()),user
def target_arrays(split,catalog,stage):
    remap=np.full(len(split['items']),-1,int);remap[catalog]=np.arange(len(catalog))
    counts=split['targets'][stage]['counts'];rel=np.zeros((len(split['users']),len(catalog)),bool)
    for j,u in enumerate(split['users']):
        local=remap[split['targets'][stage]['global_indices'][int(u)]];local=local[local>=0];rel[j,local]=1
    return rel,counts,remap

class Factory:
    def __init__(self,seed,catalog_kind='common'):
        self.seed=seed;self.s=load_split(seed);self.users=self.s['users'];self.raw=self.s['raw']
        self.folder=O/f'seed_{seed}';(self.folder/'cache').mkdir(parents=True,exist_ok=True)
        self.G=sparse.load_npz(OLD/f'outputs/run_h1/audit/friendship_binary.npz')
        self.t=transitions(self.raw,self.G,self.s['features'])
        self.B=self.t['B'];self.R=self.t['R'];self.C=self.t['C'];self.du=self.t['du'];self.da=self.t['da']
        self.degree=self.s['stats'].degree.to_numpy()
        self.catalog_kind=catalog_kind
        self.catalog=self.s['catalog'] if catalog_kind=='common' else (np.flatnonzero(self.degree>0) if catalog_kind=='training_active' else np.arange(len(self.da)))
        self.ids=self.s['items'][self.catalog];self.seen=(self.raw[self.users][:,self.catalog]>0).toarray()
        self.Rdest=self.R[:,self.catalog].tocsr();self._paths={};self._spectral={};self._cos={}
        self.T=(self.R@self.C).toarray()
        z=sparse.diags(1/np.sqrt(self.du))@self.B@sparse.diags(np.divide(1,np.sqrt(self.da),out=np.zeros_like(self.da),where=self.da>0))
        self.Z=z;self.S=(z@z.T).toarray()
        adj=sparse.bmat([[None,self.B],[self.B.T,None]],format='csr')
        _,lab=connected_components(adj,directed=False);self.reachable=lab[self.users,None]==lab[self.B.shape[0]+self.catalog][None,:]
        self._original_components=np.load(OLD/f'outputs/run_h1/seed_{seed}/cache/eligible_l1_components.npy',mmap_mode='r') if catalog_kind=='common' else None
        weights=pd.read_csv(OLD/'outputs/run_h1/metrics/selected_weights.csv')
        self.original_weights=weights[(weights.seed==seed)&(weights.model=='M8')][['alpha','beta','gamma']].iloc[0].to_numpy()
    def target(self,stage):return target_arrays(self.s,self.catalog,stage)
    def clean(self,raw):return l1(np.asarray(raw)[self.users],self.seen)
    def path(self,steps):
        if steps not in self._paths:
            if steps==3:self._paths[steps]=np.asarray(self.T@self.Rdest)
            else:self._paths[steps]=self.T@self.path(steps-2)
        return self._paths[steps]
    def ppr(self,r,scaled=True):
        a=1-r;K=np.eye(len(self.du))-a*a*self.S
        if scaled:
            # Never subtract the large direct/seen term. Exact resolvent identity.
            core=linalg.cho_solve(linalg.cho_factor(K,lower=True,check_finite=False),self.S,check_finite=False)
            H=core*np.sqrt(self.du)[None,:]/np.sqrt(self.du)[:,None]
            f=np.asarray(H[self.users]@self.Rdest)
        else:
            core=linalg.cho_solve(linalg.cho_factor(K,lower=True,check_finite=False),np.eye(len(self.du)),check_finite=False)
            H=r*core*np.sqrt(self.du)[None,:]/np.sqrt(self.du)[:,None]
            f=a*np.asarray(H[self.users]@self.Rdest)
        f[~self.reachable]=0
        return l1(f,self.seen)
    def heat(self,lam):
        if lam==1:return self.clean(self.path(3))
        inv=np.divide(1,self.da**lam,out=np.zeros_like(self.da),where=self.da>0)
        mid=(self.R@sparse.diags(inv)@self.B.T).toarray()
        raw=np.asarray(mid@self.Rdest)
        dest=np.divide(1,self.da[self.catalog]**(1-lam),out=np.zeros(len(self.catalog)),where=self.da[self.catalog]>0)
        return self.clean(raw*dest[None,:])
    def cosine(self,k):
        if k not in self._cos:
            if k<=200:neighbors=sparse.load_npz(self.s['path']/'cache/cosine_top200.npz')
            else:
                cache=self.folder/'cache/cosine_top500.npz'
                if cache.exists():neighbors=sparse.load_npz(cache)
                else:
                    neighbors=cosine_neighbors(self.s['features'],self.s['items'],max_neighbors=500)
                    sparse.save_npz(cache,neighbors)
            neighbors=truncate_neighbors(neighbors,self.s['items'],k)
            self._cos[k]=l1((self.R[self.users]@neighbors[:,self.catalog]).toarray(),self.seen)
        return self._cos[k]
    def social(self,delta,tau):
        g=self.G.copy().astype(float)
        if delta!=0:
            if not hasattr(self,'friend_cosine'):
                b=self.B.copy();norm=np.sqrt(np.asarray(b.multiply(b).sum(axis=1)).ravel())
                bn=sparse.diags(1/norm)@b
                self.friend_cosine=(bn@bn.T).tocsr()
            rr,cc=g.nonzero()
            rho=np.asarray(self.friend_cosine[rr,cc]).ravel()
            g.data=(CONFIG['social_epsilon']+rho)**delta
        if tau:
            nv=np.diff(self.raw.indptr);g=g@sparse.diags(nv/(nv+tau))
        mass=np.asarray(g.sum(axis=1)).ravel();pf=sparse.diags(np.divide(1,mass,out=np.zeros_like(mass),where=mass>0))@g
        return l1((pf[self.users]@self.Rdest).toarray(),self.seen)
    def spectral(self,form,d):
        if form not in self._spectral:
            cache=self.folder/f'cache/spectral_{form}_factors.npz'
            if cache.exists():
                q=np.load(cache);U,right,eig=q['U'],q['right'],q['eigenvalues']
            else:
                gram=self.S if form=='normalized' else (self.B@self.B.T).toarray()
                eig,U=linalg.eigh(gram,subset_by_index=[len(self.du)-128,len(self.du)-1],check_finite=False,driver='evr')
                U=U[:,::-1];eig=eig[::-1]
                operand=sparse.diags(1/np.sqrt(self.du))@self.B if form=='normalized' else self.B
                right=np.asarray(U.T@operand)
                np.savez_compressed(cache,U=U,right=right,eigenvalues=eig)
            self._spectral[form]=(U,right,eig)
        U,right,eig=self._spectral[form]
        left=U[self.users,:d]*(np.sqrt(self.du[self.users])[:,None] if form=='normalized' else 1)
        raw=left@right[:d,self.catalog]
        return l1(raw,self.seen)
    def score(self,recipe):
        kind=recipe['type']
        if kind=='base':
            name=recipe['name']
            if name in ['M5','M6','M7'] and self._original_components is not None:return self._original_components[['M5','M6','M7'].index(name)]
            if name=='M5':return self.clean(self.path(3))
            if name=='M6':return self.social(0,0)
            if name=='M7':return l1(((self.R[self.users]@self.t['PAT'])@self.t['PTA'][:,self.catalog]).toarray(),self.seen)
            if name=='M3':return self.ppr(.3,scaled=False)
            if name=='M4':return self.cosine(100)
            if name in ['M1','M2']:
                a=self.degree if name=='M1' else self.s['stats'].strength.to_numpy()
                return l1(np.broadcast_to(a[self.catalog],self.seen.shape),self.seen)
            if name=='M8':return fuse([self.score({'type':'base','name':m}) for m in ['M5','M6','M7']],self.original_weights)
            if name=='M9':
                group=friend_group(self.t['df'][self.users]);rows=pd.read_csv(OLD/'outputs/run_h1/metrics/adaptive_group_weights.csv')
                rows=rows[rows.seed==self.seed].set_index('friend_group')
                w=rows.loc[group,['alpha','beta','gamma']].to_numpy();c=np.array([self.score({'type':'base','name':m}) for m in ['M5','M6','M7']])
                return l1(np.einsum('uc,cui->ui',w,c,optimize=False))
        if kind=='ppr':return self.ppr(recipe['r'])
        if kind=='local':
            if not hasattr(self,'local_components'):
                self.local_components=np.array([self.clean(self.path(k)) for k in [3,5,7]])
            return fuse(self.local_components,recipe['weights'])
        if kind=='degree':return self.heat(recipe['lambda'])
        if kind=='cosine':return self.cosine(recipe['neighbors'])
        if kind=='social':return self.social(recipe['delta'],recipe['tau'])
        if kind=='spectral':return self.spectral(recipe['form'],recipe['dimension'])
        if kind=='semantic_mix':return fuse([self.score(recipe['diffusion']),self.score(recipe['cosine'])],[recipe['eta'],1-recipe['eta']])
        if kind=='hybrid':
            c=[self.score(x) for x in recipe['components']]
            if recipe['fusion']=='score':c=[power(x,recipe['power']) for x in c]
            else:
                c=[np.divide(1,recipe['c']+rank_positions(x,self.ids),out=np.zeros_like(x),where=x>0) for x in c]
            return fuse(c,recipe['weights'])
        if kind=='late_spectral':return fuse([self.score(recipe['hybrid']),self.score(recipe['spectral'])],[1-recipe['omega'],recipe['omega']])
        raise ValueError(recipe)
