# Limitations

- Cases, labels and graded phrasings were written by the author of the tool. Calibration shows the checks agree with those labels, not that the labels are right.
- The lexical groundedness check misses negation, reversed meaning and figures taken from the wrong sentence (accuracy 0.71 on 28 labelled outputs).
- The judge was one 8B model on 28 outputs (κ 0.37). Larger judges will behave differently; nothing here measures them.
- Real-model experiments: one machine, one model, temperature 0.7, six unchanged runs and one run per fault. The comparisons share runs, so the false-alarm counts are descriptive.
- The sign test assumes the baseline is fixed; it does not model run-to-run variance, which produced 5 false alarms in 30 unchanged comparisons.
- Categories have 8 to 30 cases, too few for tight per-category conclusions.
- MLflow tracking is tested with a local SQLite store only; no tracking server was used.
