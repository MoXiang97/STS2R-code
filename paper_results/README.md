# Paper result records

`table4_results.csv` contains the single-run synthetic-validation and real-test IoU values reported in Table 4 of the revised manuscript.

`provenance/` contains two files for every selected model/variant run:

- `dataset_input_summary.json`: training settings, split policy, input protocol, and sample counts;
- `final_ablation_summary.txt`: the final synthetic-validation and full-space real-test metrics from the checkpoint selected by synthetic-validation IoU.

Original experiment paths in the provenance JSON files are replaced by the portable `<PROJECT_ROOT>` marker. The remaining fields preserve the selected-run configuration and sample counts.
