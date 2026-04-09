# Histopathology OOD Classification

Binary patch-level classification of H&E histopathology images under domain shift (different scanners/sites between train and test).

## Setup

```bash
pip install torch torchvision h5py numpy pandas tqdm pyyaml
```

Place `train.h5`, `val.h5`, `test.h5` in the project root (they are too large for git).

## Running experiments

```bash
# Run all phases in order
python run_experiments.py --phase all

# Or run phases individually
python run_experiments.py --phase priority   # main model comparisons -> results/summary.csv
python run_experiments.py --phase ablation   # loss/optimizer grid on best model
python run_experiments.py --phase optuna     # Bayesian HP search (needs: pip install optuna)
python run_experiments.py --phase final      # retrain best Optuna config

# Filter to a specific experiment
python run_experiments.py --phase priority --exp dinov2_vitb14
```

Submissions are written to `submissions/`. Checkpoints and logs go to `results/`.

Experiments that have already run are skipped automatically (checkpoint exists check).

## Key files

| File                                | Description                                    |
| ----------------------------------- | ---------------------------------------------- |
| `pipeline.py`                     | Dataset, models, losses, training loop         |
| `run_experiments.py`              | Experiment grid, Optuna phase, main entrypoint |
| `config.yaml`                     | All hyperparameters and experiment grid        |
| `notebooks/getting_started.ipynb` | Exploratory notebook                           |
