"""Run final tests and record inspected, executed research deliverables."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import nbformat
import pandas as pd
from .preprocessing import hashes, dump_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parents[2])
    args=parser.parse_args(); out=args.output.resolve()
    root=Path(__file__).resolve().parents[1]
    test=subprocess.run([sys.executable,'-m','pytest','tests','-q','--basetemp=outputs/pytest_final_temp'],
        cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (out/'reports/tests.log').write_text(test.stdout+test.stderr,encoding='utf-8')
    assert test.returncode==0,test.stdout+test.stderr
    count=int(re.search(r'(\d+) passed',test.stdout).group(1))
    v=json.loads((out/'reports/verification.json').read_text())
    assert v['passed'] and v['issues']==[]
    audit=json.loads((out/'data_audit.json').read_text(encoding='utf-8'))
    assert hashes(args.data_dir)==audit['raw_sha256']
    n=nbformat.read(out/'reports/recommendation.ipynb',as_version=4)
    cells=[c for c in n.cells if c.cell_type=='code']
    assert all(c.execution_count is not None for c in cells)
    assert not [o for c in cells for o in c.outputs if o.output_type=='error']
    assert (out/'reports/recommendation.ipynb').read_bytes()==(root/'recommendation.ipynb').read_bytes()
    fig=[]
    for p in sorted((out/'figures').glob('*.png')):
        width,height=struct.unpack('>II',p.read_bytes()[16:24])
        assert width>=1500 and height>=900
        assert p.with_suffix('.pdf').exists()
        fig.append(dict(name=p.stem,width=width,height=height,pdf=True))
    assert len(fig)==9
    comparison=pd.read_csv(out/'reports/final_comparison_table.csv')
    assert len(comparison)==12 and not comparison.isna().any().any()
    report=(out/'reports/scientific_report.md').read_text(encoding='utf-8')
    for link in re.findall(r'\]\(([^)]+)\)',report):
        if not link.startswith('https://'):
            assert (out/'reports'/link).resolve().exists(),link
    metrics=pd.read_csv(out/'metrics/per_seed_all.csv')
    assert len(metrics)==360
    p=metrics[(metrics.catalog=='common')&(metrics.stage=='test')&(metrics.k==10)]
    summary=p.groupby('model')[['ndcg','recall','catalog_coverage']].mean().to_dict('index')
    source={f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest()
        for folder in ['src','tests'] for f in sorted((root/folder).glob('*.py'))}
    dump_json(out/'reports/delivery_source_sha256.json',source)
    initial={k.replace(chr(92),'/'):value for k,value in json.loads((out/'source_sha256.json').read_text()).items()}
    changed=[name for name,value in source.items() if initial.get(name)!=value]
    # Modeling and evaluation sources must match those used for execution.
    assert set(changed).issubset({'src/reporting.py','src/finalize.py'}),changed
    elapsed=sum(json.loads((out/f'seed_{s}/complete.json').read_text())['seconds'] for s in range(42,47))
    record=dict(passed=True,synthetic_tests_passed=count,notebook_code_cells_executed=len(cells),
        notebook_errors=0,figure_pairs=fig,comparison_rows=12,per_seed_metric_rows=360,
        raw_hashes_unchanged=True,model_sources_unchanged_since_execution=True,
        reporting_sources_updated_after_experiments=changed,independent_verification=v,
        common_test_k10_means=summary,total_seed_experiment_seconds=elapsed,
        known_limits=['No supplied analysis.ipynb','Random snapshot split, not chronology',
            'Training-linked tag policy restricts target eligibility','No graph-refitting or between-user dependence in bootstrap',
            'Top-100 cosine cutoffs sensitive to near-ties across numeric environments'])
    dump_json(out/'reports/final_artifact_audit.json',record)
    text=f'''# Execution and verification record

Authoritative result: `{out.name}`. All five seeds (42–46), all 1,874 evaluation users, all four primary models, both catalogs, and K = 5/10/20 were executed on the real dataset. Raw-weight and symmetric user-normalized PPR were also executed with validation-selected restarts. Content 50/100/200 and three tag ablations were evaluated on validation only. No user/seed/catalog sampling was used. All 18 background users remained in training.

## Successfully executed commands

From `recommendation/`:

```bash
python -m src.experiments --output outputs/{out.name}
python -m src.verify --output outputs/{out.name}
python -m src.reporting --output outputs/{out.name} --execute-notebook
python -m src.finalize --output outputs/{out.name}
```

The finalizer actually executed `python -m pytest tests -q --basetemp=outputs/pytest_final_temp`: **{count} passed**, zero failures (full output: `tests.log`). The ten tests include multiple assertions and weight formulations, not ten independent empirical trials. Python source compilation also succeeded during development.

## Verified outputs

- Independent saved-data verification passed for all five seeds: **{v['independently_recomputed_accuracy_values']:,} accuracy values** recomputed directly from ranked lists and original target sets, and **{v['recommendation_slots_checked']:,} slots** checked for unique artists, seen-history exclusion, catalog membership, and valid list sizes.
- Every seed retains exactly the same 1,874 eligible users. All original targets remain in primary denominators. All original edges/weights appear in saved split CSVs and the training/held-out edges are disjoint. Training-tag membership, unique-tagger counts, TF-IDF norms, neighbor bounds, popularity statistics, and validation-only restart selection passed.
- Exact PPR transition normalization, nonnegative probabilities, full stationary residual, and probability-mass checks passed. NetworkX agreed for three predetermined real users in every seed. Full diagnostics are in each seed's `audit/` directory; no solve/convergence failure occurred.
- Final notebook: **{len(cells)} code cells executed**, zero error outputs. Its saved copy is identical to the component notebook. **Nine figure pairs** exist (300-dpi PNG and vector PDF), with nonempty dimensions and verified report links. Key comparison/activity/named-case figures were visually inspected.
- Final primary comparison has **12 rows** (four models at three K values), with accuracy, coverage, popularity, long-tail, and completion fields. Numeric aggregate tables, all-user paired bootstrap intervals, per-user/per-seed metrics, examples, and paper text are saved. The combined per-seed table has **360 rows**, including validation/test, both catalogs, and two PPR sensitivities.
- Every original raw-file SHA-256 is unchanged. Core modeling/evaluation source hashes match experiment start. Final report/finalizer source hashes are additionally saved in `delivery_source_sha256.json`; these post-experiment changes only generate/report/check artifacts.

Total five-seed model experiment time: **{elapsed:.1f} seconds**, excluding aggregation/bootstrap, verification, figures/notebook, and this finalizer. Per-model timing conventions and tuning costs are documented in the report and seed runtime files; these are not deployment-latency benchmarks.

## Issues investigated and run history

`run_v1` is preserved. Its positive-content-candidate diagnostic initially included seen artists. V2 corrects that diagnostic, adds macro user eligibility (distinct from pooled target coverage), includes feature-fit timing, and adds a validation-only frequent-tag ablation. **All primary rankings, accuracy, and catalog-breadth values were identical between v1 and v2.** The partial v1 reporting attempt could not consume the updated eligibility schema; v2 report generation and notebook execution completed successfully.

The nominal 20%-ubiquitous-tag ablation removes no coordinates in these data. Tiny changes in its validation results were traced to floating-point re-normalization and near-tied neighbors at the hard top-100 cutoff, rather than a tag-removal effect. The dedicated `numerical_tie_audit.json` quantifies this. Primary rankings were left fixed; package versions and source hashes support reproduction in the stated environment.

The host's separate Jupyter launcher failed with Windows DLL error **WinError 623**. The notebook was instead actually executed cell-by-cell through **in-process IPython**, capturing its MIME displays, execution counts, stdout/stderr, and exceptions into a standard `.ipynb`. This preserves actual computed outputs without claiming a successful separate Jupyter-kernel launch. The notebook metadata records the execution engine; it remains an ordinary executable notebook for a working Jupyter environment. Markdown equation escape artifacts in an early report draft were also corrected and checked before delivery.

## Remaining limitations

The referenced teammate notebook was unavailable. No listening chronology supports future-prediction claims. Conservative metadata filtering limits candidate/target coverage, and some content lists remain incomplete without fallback. Top-50 history censoring yields small low-activity groups. The selected PPR restart is the upper grid boundary, not an established optimum. User-cluster bootstrap intervals condition on fitted graphs and omit between-user network dependence/refitting uncertainty. Floating-point near-ties can affect cosine-neighbor cutoffs in different numerical environments. These are disclosed scientific limitations; there is no unresolved failure of the delivered primary pipeline.

See `scientific_report.md`, `paper_ready_methods_results.md`, `recommendation_examples.md`, `verification.json`, and `final_artifact_audit.json`. Raw schemas and source attribution remain in the parent dataset README. Use a new output directory for a fresh experiment; do not overwrite the preserved runs.
'''
    (out/'reports/execution_record.md').write_text(text,encoding='utf-8')
    manifest={f.relative_to(out).as_posix():dict(bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        for f in sorted(out.rglob('*')) if f.is_file() and f.name!='artifact_manifest.json'}
    dump_json(out/'artifact_manifest.json',manifest)
    print(f'Final audit passed: {count} tests, {len(cells)} executed notebook cells, {len(fig)} figure pairs, {len(manifest)} preserved artifacts.')


if __name__=='__main__':
    main()
