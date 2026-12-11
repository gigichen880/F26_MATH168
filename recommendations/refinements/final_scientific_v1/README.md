# Final scientific refinement — frozen run_v2

Start with [scientific_refinement_report.md](scientific_refinement_report.md). The primary experiment, original notebook, original sources, raw data, and all run_v2 outputs are preserved. No additional recommender or new test evaluation is introduced.

Requested deliverables:

1. Additional PPR grid: `supplementary_validation/combined_grid_table.md`, `validation_only_grid_winners.csv`, per-user/per-seed validation metrics, saved validation rankings, and the new validation-only PNG/PDF plot.
2. Exact solver: [ppr_solver_derivation.md](ppr_solver_derivation.md).
3. Side-by-side catalogs: `existing_result_analysis/common_full_table.md` and numeric CSVs, interpreted in the refinement report.
4. Accuracy/popularity: report section 3 and paired user/catalog-overlap tables under `existing_result_analysis/`.
5. Paper text: [paper_recommendation_section.md](paper_recommendation_section.md).
6. Four existing figures: `paper_figures/`, with [standalone captions](paper_figure_captions.md) and hash provenance.
7. Presentation: [presentation_script.md](presentation_script.md).

Execution scripts, run from `recommendation/` with bytecode writes disabled:

```bash
python -B refinements/final_scientific_v1/extend_validation.py
python -B refinements/final_scientific_v1/analyze_existing.py
python -B refinements/final_scientific_v1/build_refinement_report.py
python -B refinements/final_scientific_v1/verify_refinement.py
```

These scripts refuse to overwrite their completed result directories/documents. For an independent reproduction, create a new sibling refinement directory, copy the four scripts plus the three authored paper/caption/presentation Markdown documents and the solver derivation there, and run the commands with that new directory name. Their input remains the unchanged `outputs/run_v2`; directory-relative paths keep the reproduction portable. Do not rerun the primary experiment or original reporting command as part of this refinement.

The primary r=0.30 test NDCG@10 remains 0.13509. The extended r=0.90 **validation** NDCG@10 is 0.15059; these are different evaluation partitions and cannot be substituted for one another. All new selection summaries are exploratory validation summaries. The new boundary maximum is not evidence that the global optimum was found.
