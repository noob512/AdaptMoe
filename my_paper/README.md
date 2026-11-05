# Paper and Figure Reproduction

This directory contains the source for the AdaptMoE manuscript and the
analysis code used for the experiments discussed in it. The experiment source
and reproducibility protocols remain under `experiments/`; this directory
contains the paper-facing analysis layer.

## Included inputs

- `figures/scripts/`: deterministic figure and table generators
- `figures/data/`: checked-in tidy CSV inputs used for rendering
- `data/processed/`: experiment reports used as documented data provenance
- `data/runs/**/summary.json` and `protocol.json`: compact run metadata only
- `SIAGLAN.tex` and the local ACM/BibTeX source files

Raw model outputs, profiler captures, run logs, rendered PDF/PNG files, and
LaTeX auxiliary files stay local and are intentionally excluded from Git.

## Rebuild a figure

From the repository root, install Python 3.10+ with `matplotlib` and `pandas`,
then run a generator. For example:

```bash
python3 my_paper/figures/scripts/fig3_performance_bars.py \
  --report my_paper/data/processed/RESULTS_E0_E14_CONCISE_Full.md \
  --csv /tmp/adaptmoe-fig3.csv \
  --pdf /tmp/adaptmoe-fig3.pdf \
  --png /tmp/adaptmoe-fig3.png
```

The checked-in CSV files are the reviewable analysis inputs. Generators that
require a structured raw artifact accept an explicit `--result`,
`--verification`, or `--source-root` argument; those artifacts are produced by
the corresponding runner under `experiments/` and are not part of this source
publication.
