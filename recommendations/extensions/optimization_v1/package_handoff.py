"""Create a new versioned handoff. Never alter the prior folder or archive."""
from core import *
import shutil,zipfile,re,os

ROOT=REC.parents[1]
P=ROOT/'math168_presentation_handoff_optimization_v1'
OLDP=ROOT/'math168_presentation_handoff'
def write(name,text):
    path=P/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text.strip()+'\n',encoding='utf-8')
def copy(src,relative):
    path=P/relative;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,path)
def build():
    scientific=json.loads((O/'verification/final_checks.json').read_text());assert scientific['passed']
    assert not P.exists(),'Refusing to overwrite an existing handoff version'
    shutil.copytree(OLDP,P)
    archive_docs=P/'original_reports/previous_handoff_documents';archive_docs.mkdir(exist_ok=True)
    for name in ['START_HERE.md','PROJECT_OVERVIEW.md','MATHEMATICAL_REFERENCE.md','SCIENTIFIC_FINDINGS.md','FIGURE_CATALOG.md','EXPERIMENTAL_PROTOCOL.md','PRESENTATION_BRIEF.md']:
        shutil.copy2(P/name,archive_docs/name)
    for historical in archive_docs.glob('*.md'):
        text=historical.read_text(encoding='utf-8')
        def historical_link(m):
            image,label,target=m.groups()
            if target.startswith(('http:','https:','#')):return m.group(0)
            root_target=(P/target).resolve()
            if root_target.exists():
                return image+'['+label+']('+os.path.relpath(root_target,historical.parent).replace('\\','/')+')'
            return label+' (historical reference: '+target+')'
        historical.write_text('> Historical pre-optimization document; current status is in the package root.\n\n'+re.sub(r'(!?)\[([^\]]*)\]\(([^)]+)\)',historical_link,text),encoding='utf-8')
    for name in ['package_checks.json','package_manifest.json','VERIFICATION_REPORT.md','verify_package.py']:
        if (P/'verification'/name).exists():copy(P/'verification'/name,'verification/previous_'+name)
    for f in (O/'metrics').glob('*'):
        if f.is_file():copy(f,'results/optimization_v1/'+f.name)
    for f in (O/'reports').glob('*'):
        if f.is_file():copy(f,'original_reports/optimization_v1/'+f.name)
    for f in (O/'verification').glob('*'):
        if f.is_file():copy(f,'verification/optimization_v1/'+f.name)
    for name in ['preregistered_configuration.json','preregistration_record.json','ALL_VALIDATION_SELECTIONS_LOCKED.json',
                 'test_evaluation_started.json','validation_execution_sources.json','execution_environment.json','requirements_execution.txt','protected_sources_before.json']:
        copy(O/name,'verification/optimization_v1/'+name)
    for seed in CONFIG['seeds']:
        folder=O/f'seed_{seed}'
        for name in ['selected_models.json','selection_complete.json','validation_landscape.csv','validation_user_metrics.npz',
          'conditional_validation_user_folds.csv','test_target_ranks.csv.gz','test_oracle_ceilings.csv.gz',
          'expanded_per_user.csv.gz','expanded_target_ranks.csv.gz','expanded_oracle_ceilings.csv.gz',
          'random_test_users.csv.gz','random_validation_users.csv.gz','random_validation_analytical.csv','random_test_analytical.csv',
          'original_validation_reproduction.csv','baseline_and_rank_reproduction.csv','test_complete.json']:
            copy(folder/name,f'results/optimization_v1/seed_{seed}/{name}')
    for f in O.glob('figure_source_data/*'):copy(f,'figure_source_data/optimization_v1/'+f.name)
    for f in O.glob('figures/*'):
        if f.is_file():copy(f,'figures/optimization_v1/'+f.name)
    copy(E/'plot_optimization.py','plotting_scripts/plot_optimization.py')
    for f in E.glob('*.py'):copy(f,'original_reports/optimization_v1/execution_source/'+f.name)
    copy(E/'MATHEMATICS.md','original_reports/optimization_v1/MATHEMATICS.md')
    executive=(O/'reports/EXECUTIVE_SUMMARY.md').read_text(encoding='utf-8')
    report=(O/'reports/scientific_report.md').read_text(encoding='utf-8')
    math=(P/'MATHEMATICAL_REFERENCE.md').read_text(encoding='utf-8')
    addendum=(E/'MATHEMATICS.md').read_text(encoding='utf-8')
    # Keep S for artist cosine; give the user Gram and diffusion core unique names.
    a=math.index('## 3. Exact');b=math.index('## 4. Content')
    math=math[:a]+re.sub(r'(?<![A-Za-z_])S(?![A-Za-z])','M_U',math[a:b])+math[b:]
    a=addendum.index('## C1.');b=addendum.index('## C2.')
    addendum=addendum[:a]+re.sub(r'(?<![A-Za-z_])S(?![A-Za-z])','M_U',addendum[a:b])+addendum[b:]
    a=addendum.index('## C3.');b=addendum.index('## D.')
    addendum=addendum[:a]+re.sub(r'(?<![A-Za-z_])L(?![A-Za-z])',lambda m:r'\mathcal{L}',addendum[a:b])+addendum[b:]
    write('MATHEMATICAL_REFERENCE.md','# Current mathematical reference: original methods and optimization\n\nThe original equations remain references; the optimization addendum defines the new scaled PPR, weighted diffusion, calibration, rank fusion and spectral blend. Scalar source-index notation is local to the stated derivation. The final configuration is validation-selected per split; see the parameter table.\n\n'+math+'\n\n---\n\n'+addendum)
    write('EXECUTIVE_SUMMARY.md',executive)
    write('SCIENTIFIC_FINDINGS.md',r'''
# Current scientific findings

## Mathematically established

Uniform random recommendation has hypergeometric hit counts with exact expected accuracy. Candidate/support oracles bound recovery but use held-out labels. Exact bipartite PPR admits a stable scaled high-restart resolvent and converges, after scaling unseen scores, to three-step diffusion.

The weighted strength-sensitive operators are diagonally similar to the normalized artist Gram matrix; lambda=1 equals three-step probability spreading. Shared positive power preserves each source ranking/support and changes only fusion concentration. Rank fusion supplies a common ordinal scale. Normalized spectral reconstruction is equivalent to an appropriately rescaled truncated SVD.

## Observed numerical findings
'''+executive+r'''

See the [complete scientific report](original_reports/optimization_v1/scientific_report.md), [all-K tables](original_reports/optimization_v1/all_k_comparison.md), [exact random comparison](results/optimization_v1/all_models_vs_exact_random.csv), and [final parameters](original_reports/optimization_v1/final_parameters_by_seed.csv).

## Mechanistic interpretations

Artist-strength normalization can counter broad popularity accumulation while retaining collaborative paths. Semantic diffusion and cosine can supply complementary rankings. Rank fusion reduces sensitivity to incompatible score concentration. Low-rank structure can add information missed by local paths, but its selected weight can be zero. Social reliability can improve standalone social scores without giving consistent extra value in the complete hybrid.

These are plausible interpretations of the mathematical operators and observed patterns, not identified causal mechanisms.

## Claims to avoid

- A globally optimal model or hyperparameter value was established.
- The final winner was selected from test scores.
- Every modification improves test performance or their increments add up.
- More friends cause better recommendations, or weights quantify causal importance.
- Oracle accuracy is achievable without held-out labels.
- More eligible artists necessarily improve ranking, or higher coverage proves preference correctness.
- Conditional user-fold stability is a full nested pipeline evaluation.
- Five splits are independent datasets or bootstrap intervals include refitting/network dependence.

Earlier handoff documents are retained as explicitly historical records. Their statement that no higher-restart test existed applied before this separately preregistered optimization study.
''')
    write('PRESENTATION_BRIEF.md',r'''
# Current brief for a new AI conversation

The student has **3–4 minutes** for the artist-recommendation contribution to a Math 168 Applied Mathematics / network science presentation. The audience includes mathematics students and the professor. Emphasize mathematical formulations, networks, interpretable mechanisms and verified findings rather than software implementation.

Independently develop the presentation narrative, slide count, selected equations, figures and speech. This package specifies no mandatory slide arrangement. Its many figures are alternatives, not a requirement to show them all.

Retain the original families: **popularity (Degree and Strength), PPR, TF-IDF, heterogeneous hybrid**, plus **one final validation-selected improved global hybrid**. Uniform random is an evaluation reference. Original M8 is the historical hybrid benchmark; M9, individual paths, spectral models, reliability variants, finite-order grids and pairwise ablations are supporting evidence, not separate required main-method sections.

The final hybrid is the preregistered staged procedure named FINAL_HYBRID, with its recipe chosen separately in each saved split on validation NDCG@10, then Recall@10. Do not replace it with whichever individual model has the highest observed test score.

Include substantial mathematical notation while staying understandable in the time limit. Potential mathematical content includes the exact chance expectation, eligibility/support ceilings, bipartite PPR reduction/locality, weighted strength-sensitive diffusion, and the final fusion formulation. Select what supports the argument; do not try to cover every search variant.

Read EXECUTIVE_SUMMARY.md, SCIENTIFIC_FINDINGS.md, PROJECT_OVERVIEW.md and EXPERIMENTAL_PROTOCOL.md first; use MATHEMATICAL_REFERENCE.md for full derivations. The optimization report gives actual parameter choices, negative findings, conditional contributions and accuracy–coverage trade-offs.

All new tests are exploratory because earlier test results were already examined. Parameter grids and all five selections were committed before new test evaluation. Preserve all original targets/users. Do not call the conditional user-fold check independent validation, or present unsupported causal/online-benefit claims.

The previous handoff and its original M8 results remain preserved. Its earlier absence of high-restart tests has been superseded only by this separately identified optimization study. Original proposal PDF and teammate analysis.ipynb remain unavailable.
''')
    write('PROJECT_OVERVIEW.md',r'''
# Current project overview

The project investigates artist recommendation as weighted and heterogeneous network prediction: whether personalized structure improves over popularity, how semantic information changes exposure, and which interpretable mathematical modifications improve ranking.

The HetRec 2011 snapshot has 1,892 users, 17,632 listening artists, 92,834 listening pairs, 11,946 tags and 186,479 original tag assignments. Evaluate 1,874 users; retain 18 background users in training. User–artist weights are log1p counts, friendship is binary observed topology, and artist–tag features use conservative training-linked unique-tagger TF-IDF. Histories are heavily top-50 censored.

The original graph dimensions and structural summaries remain in results/network_structure.csv and network_distributions.csv. There are 12,717 undirected friendships, 20 friendship components and no observed zero-friend users. Timestamp limitations prevent causal social or chronological forecasting claims.

## Completed study sequence

1. Frozen run_v2: Degree, Strength, PPR and TF-IDF under common/full catalogs.
2. Scientific refinement: validation-only extended restart analysis, exact derivation and exposure synthesis.
3. Heterogeneous extension: path components, M8, M9 and source ablations, labeled exploratory.
4. Current optimization: exact/Monte Carlo random reference; eligibility/support/ranking diagnostics; preregistered diffusion, calibration, semantic/social and spectral grids; all five selections locked before new tests; separate parameter-transfer catalog expansion.

The current study completed all mandatory families and preserves unsuccessful variants. Optional implicit matrix factorization, component-specific power multiplication and full nested pipeline refitting were deferred. Conditional validation user-fold checks were executed and labeled accurately.

Read EXECUTIVE_SUMMARY.md for current quantitative results, and original_reports/optimization_v1/scientific_report.md for complete interpretation. The original reports and prior handoff documents remain historical evidence, not substitutes for current status.

The original project proposal PDF and teammate analysis notebook were not accessible. Their precise findings must not be invented. All new results measure offline recovery, not user satisfaction or causal utility.
''')
    write('EXPERIMENTAL_PROTOCOL.md',(OLDP/'EXPERIMENTAL_PROTOCOL.md').read_text(encoding='utf-8').replace(
      '# Experimental protocol and evidence status','# Historical reference protocol (unchanged)')+r'''

---

# Current exploratory optimization protocol

The historical statements above describe earlier stages. **The current study has now evaluated validation-selected high-restart PPR and expanded-catalog M8 transfer as new, separately labeled exploratory experiments.** Original results remain unchanged.

All five original splits, 1,874 users, original targets, candidate exclusion, positive-score ranking and accuracy denominators are reused. Main model selection uses validation NDCG@10, secondary Recall@10, numerical tie tolerance 1e-12, then registered enumeration order. No refit on validation.

The complete grids and staged rules were written in preregistered_configuration.json before search. All five selected-model JSON files were hash-locked before the new test phase. The final model is the validation-selected staged global hybrid, not the highest new test scorer.

The new higher-restart tests do not replace the frozen r=0.30 reference. Individual/cumulative ablations are conditional formulations with retuning, not additive causal attribution. The scaled PPR solver is algebraically exact on unseen artists.

Uniform random uses 100 independent streams per split and one prefix-consistent length-20 ranking per user/repetition. Exact expectations and Monte Carlo uncertainty are separate from split SD.

Candidate/support/ranking diagnostics retain every original target. Oracles use held-out relevance and are not deployable. Preference concentration uses training-only Herfindahl tertiles; social weights use training-only similarity and friend evidence.

Catalog expansion is a separate transfer track: common, training-active and full-original catalogs, with common-validation-selected parameters held fixed. Empty semantic coverage is not filled with fabricated features.

The user-cluster bootstrap averages five differences within each user and resamples 5,000 clusters. Intervals are conditional, exploratory and pointwise. Conditional within-family user-fold stability checks hold upstream staged components fixed and are not full nested validation.

Compact results and figure inputs are packaged; full raw-data retraining requires the original repository/dataset. Large score caches and fitted factors are deliberately excluded from this handoff.
''')
    newfig=json.loads((O/'figures/figure_manifest.json').read_text(encoding='utf-8'))
    oldfig=json.loads((P/'plotting_scripts/figure_manifest.json').read_text(encoding='utf-8'))
    lines=['# Current figure catalog','','All figures are optional. The presentation retains original families and one final validation-selected hybrid; auxiliary searches are supporting evidence. New optimization figures use matching original-model colors and distinguish validation from test.','',
           '## Optimization figures','']
    for f in newfig:
        stem='figures/optimization_v1/'+f['filename']
        data=['figure_source_data/optimization_v1/'+s for s in f['sources']]
        lines+=['### '+f['id']+' — '+f['title'],'',
          '- Files: '+', '.join(f'[{ext.upper()}]({stem}.{ext})' for ext in ['png','svg','pdf'])+'.',
          '- Type: empirical; '+f['stage']+'.',
          '- Data: '+', '.join(f'[{Path(s).name}]({s})' for s in data)+'.',
          '- Reproduce: [plot_optimization.py](plotting_scripts/plot_optimization.py).',
          '- **Caption:** '+f['caption'],
          '- Caveat: '+f['caveat'],'']
        oldfig.append({'id':f['id'],'title':f['title'],'stem':stem,'sources':data,'kind':'empirical','stage':f['stage'],'scope':'optimization options',
                     'caption':f['caption'],'caveat':f['caveat'],'script':'plotting_scripts/plot_optimization.py'})
    lines+=['---','','## Preserved previous figures (historical study scope)','',
            (OLDP/'FIGURE_CATALOG.md').read_text(encoding='utf-8')]
    write('FIGURE_CATALOG.md','\n'.join(lines))
    dump(P/'plotting_scripts/figure_manifest.json',oldfig)
    gallery=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Math 168 research figure options</title><style>body{font:16px Arial;max-width:1250px;margin:35px auto;color:#263747}img{width:100%}figure{margin:35px 0}figcaption{line-height:1.5}</style><h1>Optional figures: original research and optimization</h1><p>Figure selection is independent; this is not a slide sequence.</p>']
    for f in oldfig:gallery+=['<figure><h2>'+f['id']+'</h2><img loading="lazy" src="'+f['stem']+'.png" alt="'+f['title']+'"><figcaption>'+f['caption']+'<br><em>'+f['caveat']+'</em></figcaption></figure>']
    write('FIGURE_GALLERY.html','\n'.join(gallery))
    write('START_HERE.md',r'''
# Current Math 168 presentation handoff: optimization edition

This additive edition preserves the previous research while supplying the completed optimization study. It is source material for an independent **3–4 minute** mathematical presentation, not a deck or fixed slide arrangement.

## Read first

1. [PRESENTATION_BRIEF.md](PRESENTATION_BRIEF.md): audience, scope and instructions.
2. [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md): exact chance reference and current numerical findings.
3. [SCIENTIFIC_FINDINGS.md](SCIENTIFIC_FINDINGS.md): facts, interpretation and unsupported claims.
4. [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) and [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md).
5. [MATHEMATICAL_REFERENCE.md](MATHEMATICAL_REFERENCE.md): original derivations plus optimization mathematics.
6. [FIGURE_CATALOG.md](FIGURE_CATALOG.md): optional diagrams, empirical plots, sources and captions.

## Current evidence

- [Scientific report](original_reports/optimization_v1/scientific_report.md).
- [All-K readable tables](original_reports/optimization_v1/all_k_comparison.md).
- [Unrounded results](results/optimization_v1/summary.csv).
- [Compact current comparison](results/optimization_v1/main_model_comparison.csv) and [readable table](original_reports/optimization_v1/main_model_comparison.md).
- [All models versus exact random](results/optimization_v1/all_models_vs_exact_random.csv).
- [Complete validation landscape](results/optimization_v1/complete_validation_landscape.csv).
- [Final parameter choices](original_reports/optimization_v1/final_parameters_by_seed.csv).
- [Paired uncertainty](results/optimization_v1/paired_user_cluster_bootstrap.csv).
- [Verification](verification/optimization_v1/VERIFICATION_REPORT.md).

Original results remain in results/ and original_reports/. Previous core handoff documents are retained under original_reports/previous_handoff_documents/ and are explicitly historical; they precede the newly performed high-restart tests and expanded-catalog transfer.

All new tests are exploratory. The final hybrid was chosen on validation and locked before test, not selected from new test performance. Keep the original recommendation families and one final hybrid as the main scope; other variants are optional evidence.

If ZIP upload is unsupported, upload PRESENTATION_BRIEF.md, EXECUTIVE_SUMMARY.md, MATHEMATICAL_REFERENCE.md, SCIENTIFIC_FINDINGS.md, EXPERIMENTAL_PROTOCOL.md, results/optimization_v1/summary.csv, and selected PNGs. Add FIGURE_CATALOG.md and relevant source CSVs for detailed figure interpretation.

The original proposal PDF and teammate analysis notebook remain missing. Large raw datasets and fitted caches are excluded; portable plotting is supported, full model retraining still requires the original repository/data.
''')
    write('verification/VERIFICATION_REPORT.md','# Current verification index\n\n[Optimization scientific verification](optimization_v1/VERIFICATION_REPORT.md) checks current results, source preservation and locked selection. [Previous package verification](previous_VERIFICATION_REPORT.md) records the earlier handoff. Current file hashes and ZIP checks are generated for this new edition; no previous archive is modified.')
    write('references/OPTIMIZATION_REFERENCE.md','# Weighted diffusion reference\n\nZhou et al. (2010), Solving the apparent diversity-accuracy dilemma of recommender systems, PNAS 107(10):4511–4515, DOI [10.1073/pnas.1000488107](https://doi.org/10.1073/pnas.1000488107). Bibliographic metadata verified at [PubMed](https://pubmed.ncbi.nlm.nih.gov/20176968/).\n\nThe executed operator is the explicitly defined weighted log-count, row-vector adaptation, with its lambda=1 identity independently verified. It is not a reproduction of the original binary-data experiment.')
    dump(P/'verification/optimization_handoff_metadata.json',{'created_at_utc':timestamp(),'previous_package_preserved':True,
          'new_figure_editions':len(newfig),'total_figure_editions':len(oldfig),'scientific_checks_passed':True,'presentation_structure_prescribed':False})
    # Resolve historical report navigation from the original experiment paths to copied artifacts.
    source_map={str((O/'reports'/f.name).resolve()):P/'original_reports/optimization_v1'/f.name for f in (O/'reports').iterdir()}
    for f in (P/'original_reports/optimization_v1').glob('*.md'):
        text=f.read_text(encoding='utf-8')
        def fix(m):
            image,label,target=m.groups()
            if target.startswith(('http:','https:','#')):return m.group(0)
            resolved=str((O/'reports'/target).resolve())
            if resolved in source_map:
                return image+'['+label+']('+os.path.relpath(source_map[resolved],f.parent).replace('\\','/')+')'
            return label+' (source reference: '+target+')'
        f.write_text(re.sub(r'(!?)\[([^\]]*)\]\(([^)]+)\)',fix,text),encoding='utf-8')
    print('Created new handoff directory:',P,flush=True)

if __name__=='__main__':build()
