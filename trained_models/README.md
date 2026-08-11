# Trained models

QEq and ACKS2 checkpoints are grouped by dataset and model type.

Each model directory contains:

- `best_model.pth`: trained model parameters
- `config.yaml`: the configuration saved with that checkpoint
- `test_indexes.json`: the held-out indexes used for evaluation

Prepare the datasets first, then run from the repository root:

```bash
ACKS2_DEVICE=cuda bash scripts/submit_test_trained_model_rmse.sh trained_models/ag3/acks2
```

Use `ACKS2_DEVICE=cpu` for CPU evaluation.
