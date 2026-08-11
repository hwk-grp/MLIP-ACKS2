# A Charge-Consistent Long-Range Machine-Learned Interatomic Potential Compatible with Quantum Linear System Algorithms

NequIP with QEq and ACKS2 charge equilibration.

## Install

```bash
./scripts/bootstrap_env.sh cuda
conda activate nequip-acks2
```

For a CPU environment, run `./scripts/bootstrap_env.sh cpu`. To install
manually, use `environment.yml` and the appropriate requirements file, then:

```bash
pip install --no-deps -e .
```

## Train

```bash
nequip-train configs/qeq/ag3_qeq.yaml
nequip-train configs/acks2/ag3_acks2.yaml
```

Other training inputs are under `configs/`.

## Evaluate

Trained QEq and ACKS2 models are under `trained_models/`. After preparing the
datasets, run:

```bash
ACKS2_DEVICE=cuda bash scripts/submit_test_trained_model_rmse.sh \
  trained_models/ag3/acks2
```

See `trained_models/README.md` for the directory layout.

## Data

```bash
python scripts/prepare_datasets.py
```

See `datasets/README.md` for data sources and `docs/ATTRIBUTION.md` for
citations.
