# Taste-community and friendship comparison

This analysis tests whether the three supplied communities inferred from
artist-listening tastes align with actual Last.fm friendship edges.

## Reproduce

From the repository root, create and activate a virtual environment and install
the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r friendship_community_comparison/requirements.txt
python3 friendship_community_comparison/compare_communities.py
```

The script resolves paths relative to its own location and regenerates
`results/` in place. The 10,000 permutations use seed 168.

## Method

The primary measure is the modularity of the supplied taste partition on the
friendship subgraph induced by those users. A fixed-size label-permutation test
keeps the friendship graph, node degrees, and community sizes unchanged. The
analysis also reports within-community enrichment, cross-community mixing,
community-level diagnostics, graph coverage, and a machine-readable audit.
Only friendships with both endpoints among the 144 supplied users enter the
alignment test. The test treats the listening-based community labels as fixed.

## Files

- [compare_communities.py](compare_communities.py) loads the inputs, runs the
  alignment test, and generates the audit, summary tables, and figure.
- [taste_communities.csv](taste_communities.csv) contains the 144 supplied
  assignments for communities 0, 1, and 2.
- The [shared Last.fm dataset](../hetrec2011-lastfm-2k/) provides the raw
  friendship and listening records.
- The [results report](results/COMMUNITY_FRIENDSHIP_COMPARISON.md) summarizes
  the results and interpretation. The [audit](results/audit.json) records
  coverage and graph integrity checks.
- The [output tables](results/tables/) include the exact friendships used in
  the test, each user's induced and external friendship degree, and the
  community-level and overall results.
