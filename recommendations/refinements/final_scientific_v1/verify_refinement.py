"""Check preservation, exact-solver algebra, and scientific deliverables."""
from pathlib import Path
import hashlib
import json
import re
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from extend_validation import fingerprint, dump, ROOT, HERE, SEEDS, ADDED


def mathematical_checks():
    from scipy import sparse
    from src.personalized_pagerank import BipartitePPR
    raw=sparse.csr_matrix([[10.,1.,0.,0.],[0.,2.,8.,0.],[0.,0.,0.,4.]])
    model=BipartitePPR(raw,'log')
    rmat,cmat=model.R.toarray(),model.C.toarray()
    T=rmat@cmat
    du=np.diag(np.sqrt(model.du))
    dui=np.diag(1/np.sqrt(model.du))
    assert np.allclose(T,dui@model.M@du,atol=1e-14)
    assert np.linalg.eigvalsh(model.M).min()>-1e-13
    assert np.linalg.eigvalsh(model.M).max()<1+1e-13
    P=np.block([[np.zeros((3,3)),rmat],[cmat,np.zeros((4,4))]])
    rows=[]
    with threadpool_limits(limits=4):
        for restart in [.1,.15,.2,.3]+ADDED:
            model.solve(restart)
            a=1-restart
            A=np.eye(3)-a*a*model.M
            minimum=float(np.linalg.eigvalsh(A).min())
            assert minimum>=restart*(2-restart)-1e-13
            L=np.linalg.cholesky(A)
            assert np.allclose(A,L@L.T,atol=1e-14)
            scores=np.vstack([s for _,s in model.score_batches([0,1,2])])
            for u in range(3):
                e=np.zeros(7);e[u]=1
                full=np.linalg.solve(np.eye(7)-a*P.T,restart*e)
                err=float(np.max(np.abs(np.r_[model.H[u],scores[u]]-full)))
                assert err<1e-12
                assert np.isclose(model.H[u].sum(),1/(2-restart),atol=1e-13)
                assert np.isclose(scores[u].sum(),(1-restart)/(2-restart),atol=1e-13)
                basis=np.eye(3)[u]
                series=np.zeros(4)
                for k in range(180):
                    series+=restart*a**(2*k+1)*(basis@rmat)
                    basis=basis@T
                path_error=float(np.max(np.abs(series-scores[u])))
                assert path_error<1e-12
                rows.append(dict(restart=restart,source_user=u,min_symmetric_eigenvalue=minimum,
                    positive_definite_lower_bound=restart*(2-restart),full_block_vs_reduced_max_error=err,
                    odd_path_series_max_error=path_error))
    return rows


def run():
    out=HERE/'verification'
    if out.exists():
        raise SystemExit('Final verification output already exists; preserve it.')
    out.mkdir()
    frozen=ROOT/'outputs/run_v2'
    before=json.loads((HERE/'frozen_run_v2_before.json').read_text())
    assert fingerprint(frozen)==before
    originals=json.loads((HERE/'existing_sources_before.json').read_text())
    assert all(hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==value for name,value in originals.items())
    supplement=json.loads((HERE/'supplementary_validation/verification.json').read_text())
    assert supplement['passed'] and supplement['no_new_test_metrics']
    assert supplement['additional_seed_restart_pairs']==30
    assert supplement['independent_metric_values_checked']==1349280
    combined=pd.read_csv(HERE/'supplementary_validation/combined_common_validation_ndcg10.csv')
    assert len(combined)==50 and set(combined.seed)==set(SEEDS)
    winners=pd.read_csv(HERE/'supplementary_validation/validation_only_grid_winners.csv')
    for seed,g in combined.groupby('seed'):
        chosen=g.sort_values(['ndcg','restart'],ascending=[False,True]).iloc[0]
        saved=winners.loc[winners.seed==seed].iloc[0]
        assert chosen.restart==saved.exploratory_validation_best_restart
        assert np.isclose(chosen.ndcg,saved.validation_ndcg10)
        assert saved.primary_test_restart_unchanged==.3 and not saved.new_test_metrics_computed
        assert (g.sort_values('restart').ndcg.diff().dropna()>0).all()
    figures=pd.read_csv(HERE/'paper_figures/provenance.csv')
    assert len(figures)==8 and figures.figure.nunique()==4
    for row in figures.itertuples():
        assert hashlib.sha256((HERE/row.copy).read_bytes()).hexdigest()==row.sha256
        assert hashlib.sha256((ROOT/row.source).read_bytes()).hexdigest()==row.sha256
    expected_docs=['scientific_refinement_report.md','paper_recommendation_section.md',
        'ppr_solver_derivation.md','paper_figure_captions.md','presentation_script.md','README.md']
    for name in expected_docs:
        s=(HERE/name).read_text(encoding='utf-8')
        assert not any(chr(c) in s for c in [8,9,12,13]),name
        assert s.count('$')%2==0,name
        for link in re.findall(r'\]\(([^)]+)\)',s):
            if not link.startswith('http') and not link.startswith('verification/'):
                assert (HERE/link).resolve().exists(),(name,link)
    derivation=(HERE/'ppr_solver_derivation.md').read_text(encoding='utf-8')
    assert chr(92)+'begin{pmatrix}' in derivation
    assert chr(92)+'lambda_j' in derivation
    paper=(HERE/'paper_recommendation_section.md').read_text(encoding='utf-8')
    for value in ['0.1351','0.0835','0.0624','0.0521','0.15059','0.13357','75.95%','0.13530']:
        assert value in paper,value
    stages=[]
    for paragraph in (HERE/'presentation_script.md').read_text(encoding='utf-8').split(chr(10)*2):
        if paragraph.startswith(('#','**Target','[Show')):
            continue
        stages.append(paragraph)
    spoken_words=len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b",' '.join(stages)))
    assert spoken_words==626 and 3<spoken_words/140<5
    algebra=mathematical_checks()
    pd.DataFrame(algebra).to_csv(out/'solver_mathematical_checks.csv',index=False)
    means=combined.groupby('restart').ndcg.mean()
    report=dict(passed=True,frozen_run_files_unchanged=len(before),original_sources_unchanged=len(originals),
        new_restart_seed_evaluations=30,new_test_evaluations=0,
        independent_validation_metric_values_checked=supplement['independent_metric_values_checked'],
        all_validation_users_per_split=1874,
        frozen_primary_restart=.3,exploratory_validation_max_restart_each_split=.9,
        mean_validation_ndcg_at_030=float(means.loc[.3]),mean_validation_ndcg_at_090=float(means.loc[.9]),
        full_block_reduced_and_odd_path_checks=len(algebra),
        max_full_block_solver_error=max(x['full_block_vs_reduced_max_error'] for x in algebra),
        max_odd_path_series_error=max(x['odd_path_series_max_error'] for x in algebra),
        four_existing_figures_copied_byte_identically=True,presentation_spoken_words=spoken_words,
        paper_manuscript_words_including_math_markup=len(paper.split()),
        original_sources_include_raw_data_notebook_code_readme_requirements=True,
        no_primary_protocol_or_algorithm_changes=True,issues=[])
    dump(out/'final_checks.json',report)
    text=f'''# Execution and preservation record

All seven requested refinements are complete. The authoritative primary experiment remains **`outputs/run_v2`**. No original output, original source module, dataset, notebook, README, or requirement file was changed.

## Executed analyses

- Added six restart probabilities (0.40–0.90) to the same log-weighted PPR model for all five saved splits: **30** additional model evaluations, **1,874 users per split**, both existing candidate catalogs, K=5/10/20, and **validation targets only**.
- Loaded the original four restart-grid validation points without rerunning or replacing them. Chose descriptive grid maxima using common-catalog validation NDCG@10 with smaller-restart ties. All five maxima are 0.90; frozen primary-test restart remains 0.30.
- Compared existing common/full test metrics, recommendation-list identity, head/tail recovery, mean popularity, catalog unions, and paired user differences by reading frozen saved outputs. These retrospective descriptions are not new test evaluations of a high-restart model.
- Prepared the exact mathematical derivation, paper section, four unchanged existing figure pairs/captions, and a **{spoken_words}-word** presentation script. The new extended-grid plot is separately labeled supplementary validation.

## Successful verification

- **{len(before)} frozen run_v2 files** retain exactly their original names and SHA-256 content hashes, including original reports, figures, splits, test metrics, recommendations, and the primary artifact manifest.
- **{len(originals)} original source/data files** also match the before snapshot; imports used `python -B` to avoid modifying existing bytecode caches.
- **{supplement['independent_metric_values_checked']:,} additional validation metric values** were independently recomputed from saved validation rankings and original validation relevance sets. Per-seed means, candidate filtering, absence of training-history recommendations, distinctness, user counts, and coverage unions passed. There are **zero new high-restart test evaluations**.
- Full stationary residuals and mass checks passed across all added configurations (maximum residual {supplement['max_stationary_residual']:.3e}; maximum mass error {supplement['max_probability_mass_error']:.3e}). Ten real-data endpoint comparisons against NetworkX passed, with maximum artist-score difference {supplement['max_networkx_abs_error']:.3e}.
- **{len(algebra)} synthetic source/restart checks** independently verified block-matrix solutions against the reduced solver, similarity transforms, positive-definite eigenvalue bounds, Cholesky factorization, user/artist mass formulas, and the odd-path series. Maximum full-block/reduced discrepancy was {report['max_full_block_solver_error']:.3e}.
- All four chosen raster/vector figure pairs are byte-identical to their frozen originals. Markdown links, equation-command preservation, control characters, key numerical claims, and script length were checked. The 626-word script takes approximately 4:10–4:30 at 140–150 words/minute before brief transitions.

## Execution issue resolved

All additional model scores and metric files completed on the first sweep. Its first independent-verification loop repeatedly decompressed an artist-ID array from NPZ files and was interrupted because of avoidable overhead. Verification was rewritten to cache ID mappings and recompute metrics in batches, then completed successfully through `extend_validation.py --verify-only` using the **already saved** model outputs. No model was rerun, no result was fabricated, and no frozen file was changed. A fresh reproduction uses the corrected verification automatically.

## Reproduce additively

See the local README. In a fresh sibling refinement directory, the order is `extend_validation.py`, `analyze_existing.py`, `build_refinement_report.py`, then `verify_refinement.py`, all run with `python -B`. Existing result directories are protected against accidental overwriting. Use the saved validation stage labels; never interpret the 0.15059 validation score at restart 0.90 as a replacement for the original 0.13509 test score at restart 0.30.

## Scientific limits

The added sweep reuses validation data after the primary analysis and is exploratory. A maximum at 0.90 is again a grid-boundary observation, not a global optimum or a demonstrated test gain. Catalog membership differs from positive-score support; coverage percentages have different denominators in the two catalogs. Popularity correlations are descriptive, user tastes and exclusions are confounders, and the repeated-user bootstrap from the frozen analysis is conditional on fitted graphs. No new algorithm, causal claim, or adjusted significance claim is introduced.
'''
    (out/'execution_record.md').write_text(text,encoding='utf-8')
    assert fingerprint(frozen)==before
    manifest={p.relative_to(HERE).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(HERE.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json'}
    dump(HERE/'artifact_manifest.json',manifest)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    run()
