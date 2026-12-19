# experiments/

The experiment log and the saved curves live in `results/`, because every notebook and `src/train.py` write there:

| What | File |
|---|---|
| Experiment log (one row per run and split: run id, date, author, model, hyperparameters, seed, training time, parameters, train / validation metrics) | `results/experiments.csv` |
| Epoch-by-epoch training histories | `results/histories_m4.json` |
| Learning curves and study plots | `results/figures/m3_learning_curves.png`, `results/figures/m4_learning_curves.png`, `results/figures/m4_*.png` |
| Summary tables of the tuning and ablation studies | `results/m4_tuning_summary.csv`, `results/m4_ablation_summary.csv`, `results/m4_seed_summary.csv` |
| Configuration of every run | `configs/*.json` |

To add a run: `python -m src.train --config configs/<file>.json` (it appends to `results/experiments.csv`).
