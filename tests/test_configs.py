from pathlib import Path

import pytest


pytest.importorskip("torch")
pytest.importorskip("torch_scatter")
pytest.importorskip("ase")
pytest.importorskip("e3nn")
yaml = pytest.importorskip("yaml")

from nequip.model import model_from_config  # noqa: E402
from nequip.nn._electrostatic import ACKS2, Qeq  # noqa: E402
from nequip.nn._ewald import EwaldACKS2, EwaldQeq  # noqa: E402
from nequip.scripts.train import default_config  # noqa: E402
from nequip.utils import Config  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    ("configs/qeq/carbon_chain_qeq.yaml", "qeq"),
    ("configs/qeq/ag3_qeq.yaml", "qeq"),
    ("configs/qeq/cu_bta_qeq.yaml", "qeq"),
    ("configs/acks2/carbon_chain_acks2.yaml", "acks2"),
    ("configs/acks2/ag3_acks2.yaml", "acks2"),
    ("configs/acks2/cu_bta_acks2.yaml", "acks2"),
]


@pytest.fixture(autouse=True)
def _repository_root(monkeypatch):
    monkeypatch.chdir(ROOT)


def _load_config(path):
    return Config.from_file(str(ROOT / path), defaults=default_config)


@pytest.mark.parametrize("path,model_type", CONFIGS)
def test_training_config(path, model_type):
    config = _load_config(path)
    assert config["model_type"] == model_type
    assert config["n_train"] > 0
    assert config["n_val"] > 0

    config["avg_num_neighbors"] = 1.0
    model = model_from_config(config, initialize=False)
    if model_type == "acks2":
        layer_type = EwaldACKS2 if config["pbc"] else ACKS2
    else:
        layer_type = EwaldQeq if config["pbc"] else Qeq
    assert sum(isinstance(module, layer_type) for module in model.modules()) == 1


def test_evaluation_metrics_match_training_metrics():
    with (ROOT / "configs/base.yaml").open(encoding="utf-8") as handle:
        training = yaml.safe_load(handle)
    with (ROOT / "configs/evaluation/test_rmse.yaml").open(
        encoding="utf-8"
    ) as handle:
        evaluation = yaml.safe_load(handle)
    assert evaluation["metrics_components"] == training["metrics_components"]


def test_plain_nequip_has_no_charge_equilibration_layer():
    config = _load_config("configs/qeq/carbon_chain_qeq.yaml")
    config["model_type"] = "nequip"
    config["avg_num_neighbors"] = 1.0
    model = model_from_config(config, initialize=False)

    layers = (Qeq, ACKS2, EwaldQeq, EwaldACKS2)
    assert not any(isinstance(module, layers) for module in model.modules())
