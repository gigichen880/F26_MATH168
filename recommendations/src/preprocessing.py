"""Data provenance, deterministic user splits, and training-only metadata."""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import sparse


def dump_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x)), encoding='utf-8')


def hashes(data_dir):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(data_dir).iterdir()) if p.is_file()}


@dataclass
class Dataset:
    edges: pd.DataFrame
    tags: pd.DataFrame
    artists: pd.DataFrame
    tag_names: pd.DataFrame
    users: np.ndarray
    items: np.ndarray
    audit: dict


def load_data(data_dir):
    p = Path(data_dir)
    e = pd.read_csv(p/'user_artists.dat', sep='\t')
    t = pd.read_csv(p/'user_taggedartists.dat', sep='\t')
    a = pd.read_csv(p/'artists.dat', sep='\t', encoding='utf-8')
    tn = pd.read_csv(p/'tags.dat', sep='\t', encoding='latin-1')
    ts = pd.read_csv(p/'user_taggedartists-timestamps.dat', sep='\t')
    f = pd.read_csv(p/'user_friends.dat', sep='\t')
    users, items = np.sort(e.userID.unique()), np.sort(e.artistID.unique())
    e['u'] = pd.Index(users).get_indexer(e.userID)
    e['i'] = pd.Index(items).get_indexer(e.artistID)
    e['log_weight'] = np.log1p(e.weight)
    n = e.groupby('userID').size()
    dates = pd.to_datetime(t[['year','month','day']], errors='coerce')
    audit = dict(users=len(users), listening_artists=len(items), interactions=len(e),
        expected_counts_match=(len(users),len(items),len(e)) == (1892,17632,92834),
        duplicate_listening_pairs=int(e.duplicated(['userID','artistID']).sum()),
        invalid_weights=int((~np.isfinite(e.weight) | (e.weight<=0)).sum()),
        missing_listening_values=int(e[['userID','artistID','weight']].isna().sum().sum()),
        missing_artist_metadata=int((~e.artistID.isin(a.id)).sum()),
        artist_metadata_rows=len(a), duplicate_artist_ids=int(a.id.duplicated().sum()),
        missing_picture_urls=int(a.pictureURL.isna().sum()),
        tags_defined=len(tn), tag_assignments=len(t), tagged_artists=int(t.artistID.nunique()),
        listening_artists_with_any_original_tags=int(np.isin(items,t.artistID.unique()).sum()),
        original_tag_covered_listening_interactions=int(e.artistID.isin(t.artistID).sum()),
        duplicate_tag_triples=int(t.duplicated(['userID','artistID','tagID']).sum()),
        unknown_tag_ids=int((~t.tagID.isin(tn.tagID)).sum()),
        tagged_artists_without_metadata=int(t.loc[~t.artistID.isin(a.id),'artistID'].nunique()),
        tag_assignments_without_metadata=int((~t.artistID.isin(a.id)).sum()),
        invalid_tag_dates=int(dates.isna().sum()), tag_dates_before_2000=int((dates.dt.year<2000).sum()),
        timestamp_tag_keys_match=bool(set(map(tuple,t[['userID','artistID','tagID']].to_numpy())) == set(map(tuple,ts[['userID','artistID','tagID']].to_numpy()))),
        tags_matching_any_listening_pair=len(t.merge(e[['userID','artistID']],on=['userID','artistID'])),
        friendship_rows=len(f), evaluated_users=int((n>=10).sum()), background_users=int((n<10).sum()),
        user_activity_quantiles=n.quantile([0,.25,.5,.75,1]).to_dict(), raw_sha256=hashes(p),
        teammate_notebook_present=bool((p/'analysis.ipynb').exists()))
    if audit['duplicate_listening_pairs'] or audit['invalid_weights'] or audit['missing_listening_values']:
        raise ValueError('Invalid listening input: resolve rather than silently aggregate/drop')
    return Dataset(e,t,a,tn,users,items,audit)


def split_edges(edges, seed):
    """0=train, 1=validation, 2=test; sorted input IDs and one fixed RNG."""
    rng = np.random.default_rng(seed)
    part = np.zeros(len(edges), dtype=np.int8)
    for _, g in edges.groupby('userID', sort=True):
        ix = g.sort_values('artistID').index.to_numpy()
        if len(ix) < 10:
            continue
        nh = max(1, int(np.floor(.1*len(ix)+.5)))
        ix = rng.permutation(ix)
        part[ix[:nh]] = 1
        part[ix[nh:2*nh]] = 2
    return part


def training_matrix(data, part):
    tr = data.edges.loc[part==0]
    return sparse.csr_matrix((tr.weight.to_numpy(float),(tr.u,tr.i)),shape=(len(data.users),len(data.items)))


def training_tags(data, part):
    tr = data.edges.loc[part==0,['userID','artistID']]
    allowed = data.tags.merge(tr,on=['userID','artistID'],how='inner',validate='many_to_one')
    allowed = allowed.loc[allowed.tagID.isin(data.tag_names.tagID)].drop_duplicates(['userID','artistID','tagID'])
    assert not len(allowed.merge(data.edges.loc[part!=0,['userID','artistID']],on=['userID','artistID']))
    c = allowed.groupby(['artistID','tagID']).userID.nunique().reset_index(name='count')
    ii = pd.Index(data.items).get_indexer(c.artistID)
    tags = np.sort(data.tag_names.tagID.unique())
    jj = pd.Index(tags).get_indexer(c.tagID)
    counts = sparse.csr_matrix((c['count'].to_numpy(float),(ii,jj)),shape=(len(data.items),len(tags)))
    return counts, allowed, tags


def activity_group(n):
    return '10–39 artists' if n<40 else ('40–49 artists' if n<50 else '50 artists')
