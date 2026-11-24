# Friendship–Taste Homophily

This directory contains Zhiyi Chen's complete friendship-homophily analysis
for the HetRec 2011 Last.fm dataset. It tests whether friends have more similar
music tastes than degree- and activity-matched non-friends.

## Directory contents

```text
friendship_homophily/
├── README.md
├── friendship_homophily.py       # Complete Python implementation
├── requirements.txt              # Python dependencies
└── results/
    ├── FRIENDSHIP_HOMOPHILY.md    # Methods, results, limitations, presentation script
    ├── figures/                   # Presentation figures
    └── tables/                    # Summary, balance, and pair-level CSV outputs
```

The raw dataset remains in the repository-level
`hetrec2011-lastfm-2k/` directory. The Python script
locates that dataset and writes into this directory regardless of the current
working directory.

## Python quick start

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r friendship_homophily/requirements.txt
python3 friendship_homophily/friendship_homophily.py
```

The script writes [CSV tables](results/tables/) and [PNG figures](results/figures/).

## Main result

Using the primary tag-semantic profile, friends had mean cosine similarity
0.682 compared with 0.502 for matched non-friends. The difference
was positive under all four profile definitions, with node-label permutation
tests producing `p < 0.001`.

See [the complete analysis](results/FRIENDSHIP_HOMOPHILY.md) for methodology,
matching diagnostics, figures, report-ready prose, and limitations.
