# GitHub source upload

This folder contains the original recommendation source files, tests, executed notebook, and Markdown documentation, copied without changing their contents. All additions are contained in `recommendations/`; existing repository files are preserved.

## Data and reproduction

The shared dataset is already at `../hetrec2011-lastfm-2k/` in this repository. From `recommendations/`, use an explicit data path:

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q --basetemp=outputs/pytest_temp
python -m src.experiments --data-dir ../hetrec2011-lastfm-2k --output outputs/run_new
python -m src.verify --data-dir ../hetrec2011-lastfm-2k --output outputs/run_new
python -m src.reporting --data-dir ../hetrec2011-lastfm-2k --output outputs/run_new --execute-notebook
python -m src.finalize --data-dir ../hetrec2011-lastfm-2k --output outputs/run_new
```

## Included and local-only files

- Core implementation: `src/`, `tests/`, `requirements.txt`, and `recommendation.ipynb`.
- Additional source: `extensions/heterogeneous_v1/`, `extensions/optimization_v1/`, and `refinements/final_scientific_v1/`.
- Original source documentation is retained verbatim, including references to historical local output artifacts.
- Generated experiment outputs, matrices, caches, archives, and supplementary data files are not part of this code upload. The notebook retains its saved displays, but rerunning its result-reading cells and the extension analyses requires the corresponding saved outputs or regenerated prerequisites. Links to omitted local results in the original READMEs will not resolve in this source-only copy.

The upload verifies byte-for-byte source copies. It does not rerun the historical experiments or claim that their output artifacts are included.