# Friendship–Taste Homophily

This directory contains Zhiyi Chen's complete friendship-homophily analysis
for the HetRec 2011 Last.fm dataset. It tests whether friends have more similar
music tastes than degree- and activity-matched non-friends.

## Directory contents

```text
friendship_homophily/
├── README.md
├── friendship_homophily.py       # Profiles, matching, inference, and plots
├── requirements.txt              # Python dependencies
└── results/
    ├── FRIENDSHIP_HOMOPHILY.md    # Methods, results, and limitations
    ├── figures/                   # Similarity distributions, effects, and permutation null
    └── tables/                    # Profile counts, balance, effects, and individual pair scores
```

The script reads `user_artists.dat`, `user_friends.dat`, and
`user_taggedartists.dat` from the repository-level `hetrec2011-lastfm-2k/`
directory. All paths are resolved relative to the script.

## Python quick start

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r friendship_homophily/requirements.txt
python3 friendship_homophily/friendship_homophily.py
```

The fixed seed reproduces the matching, 2,000 paired bootstrap resamples, and
1,000 profile permutations per representation. Running the script regenerates
the [CSV tables](results/tables/) and [PNG figures](results/figures/) in place.

Matching pairs users by their joint friendship-degree and listening-activity
bins. The same matched pairs are used for the log-weighted tag-semantic profile
and the three artist profiles (log counts, binary listening, and raw counts).
The permutation test shuffles complete profiles across users while preserving
both lists of pairs. The bootstrap intervals summarize the observed pair-level
gaps descriptively because individual users can appear in multiple pairs.

## Main result

Using the primary tag-semantic profile, friends had mean cosine similarity
0.682 compared with 0.502 for matched non-friends. The difference
was positive under all four profile definitions, with node-label permutation
tests producing `p < 0.001`.

See [the complete analysis](results/FRIENDSHIP_HOMOPHILY.md) for methodology,
matching diagnostics, figures, report-ready prose, and limitations.
