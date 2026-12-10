# Taste communities versus friendship structure

## Result

The three supplied listening-taste communities show **positive alignment** with the friendship graph induced by their 144 users. Of 436 friendships inside this user set, 427 (97.9%) connect users in the same taste community. From community sizes alone, 48.1% of all possible user pairs are same-community, so within-community friendship is enriched by 2.04×.

The taste partition has friendship modularity **Q = 0.257** and categorical assortativity **r = 0.926**. In 10,000 permutations that kept the friendship graph and group sizes (7, 51, 86) fixed, the mean modularity was -0.008; the one-sided Monte Carlo test gave **p < 0.0001**. This is the primary inferential result. The ordinary dyad odds ratio is 55.96, but its Fisher p-value is only descriptive because network dyads are dependent.

![Friendship mixing and permutation test](figures/taste_friendship_alignment.png)

## Community-level audit

| Community | Users | Internal edges | Density | Conductance | Null expected | z | p (one-sided) | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 7 | 5 | 0.238 | 0.000 | 0.88 | 3.70 | 0.0118 | 0.0236 |
| 1 | 51 | 62 | 0.049 | 0.068 | 54.04 | 0.54 | 0.2796 | 0.2796 |
| 2 | 86 | 360 | 0.098 | 0.012 | 154.66 | 8.21 | 0.0001 | 0.0003 |

The mixing-count table is in `tables/friendship_mixing_counts.csv`. Diagonal cells are friendships within a taste community; upper-triangle off-diagonal cells are friendships between communities.
Community-specific permutation p-values are Holm-adjusted across the three follow-up tests. Community 1 is not individually enriched; the global result is driven mainly by community 2, with additional evidence for the small community 0.

## Coverage and interpretation

- All 144 supplied IDs are unique and occur in both the listening and friendship files.
- The induced graph has 436 edges, 12 isolates, 15 connected components, and a largest component of 125 users.
- Selected users have 883 friendship edges to users outside this 144-user set. The induced graph captures 49.7% of their friendship-edge endpoints. This makes the test valid for alignment *within the supplied subset*, but not a complete description of their social neighborhoods.
- Community sizes are highly unequal (7, 51, 86). Raw within-edge percentage alone is therefore misleading; modularity and fixed-size permutations correct for expected mixing under those sizes and the observed degree sequence.
- This is an association test. It cannot distinguish taste-based friendship selection, social influence, or shared outside causes.
- The taste communities must have been learned without using friendship edges. If friendship data entered their construction or tuning, this comparison would be circular.

## Reproduce

From the repository root:

```bash
python3 friendship_community_comparison/compare_communities.py
```

The run is deterministic (`seed=168`) and writes the summary tables, figure, and machine-readable `audit.json` under `friendship_community_comparison/results/`.
