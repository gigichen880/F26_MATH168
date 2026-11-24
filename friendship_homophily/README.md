# Friendship–Taste Homophily

This directory contains Zhiyi Chen's complete friendship-homophily analysis
for the HetRec 2011 Last.fm dataset. It tests whether friends have more similar
music tastes than degree- and activity-matched non-friends.

## Directory contents

```text
friendship_homophily/
├── README.md
├── friendship_homophily.py       # Complete Python implementation
├── friendship_homophily.R        # Equivalent R implementation
├── requirements.txt              # Python dependencies
└── results/
    ├── FRIENDSHIP_HOMOPHILY.md    # Methods, results, limitations, presentation script
    ├── figures/                   # R and Python presentation figures
    └── tables/                    # Summary, balance, and pair-level CSV outputs
```

The raw dataset remains in the repository-level
`hetrec2011-lastfm-2k/` directory so it is not duplicated. Both implementations
locate that dataset and write into this directory regardless of the current
working directory.

## Python quick start

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r friendship_homophily/requirements.txt
python3 friendship_homophily/friendship_homophily.py
```

The Python implementation writes tables with a `_python.csv` suffix and figures
with a `_python.png` suffix under `friendship_homophily/results/`.

## R quick start

The R implementation requires `data.table`, `Matrix`, `ggplot2`, and `scales`.
Run it from the repository root with:

```bash
Rscript friendship_homophily/friendship_homophily.R
```

## Main result

Using the primary tag-semantic profile, friends had mean cosine similarity
0.682 compared with approximately 0.50 for matched non-friends. The difference
was positive under all four profile definitions, with node-label permutation
tests producing `p < 0.001`.

See [the complete analysis](results/FRIENDSHIP_HOMOPHILY.md) for methodology,
matching diagnostics, figures, report-ready prose, and limitations.
