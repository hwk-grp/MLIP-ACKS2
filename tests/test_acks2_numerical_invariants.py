import pytest


torch = pytest.importorskip("torch", reason="ACKS2 numerical checks require PyTorch")
pytest.importorskip(
    "torch_scatter",
    reason="ACKS2 numerical checks require torch-scatter",
)
pytest.importorskip("ase", reason="ACKS2 numerical checks require ASE")
pytest.importorskip("e3nn", reason="ACKS2 numerical checks require e3nn")

from e3nn.o3 import Irreps  # noqa: E402

from nequip.data import AtomicDataDict  # noqa: E402
from nequip.nn._electrostatic import ACKS2  # noqa: E402


@pytest.fixture
def small_cpu_acks2():
    return ACKS2(
        atomic_numbers=[1, 6],
        irreps_in={
            AtomicDataDict.NODE_FEATURES_KEY: Irreps("32x0e"),
            AtomicDataDict.TOTAL_CHARGE_KEY: Irreps("1x0e"),
        },
    ).cpu()


def _small_x_matrix(model):
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [2.7, 0.2, 0.0]],
        dtype=torch.float32,
    )
    species = torch.tensor([0, 1, 0], dtype=torch.long)
    edge_index = torch.tensor(
        [[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]],
        dtype=torch.long,
    )
    ptr = torch.tensor([0, 3], dtype=torch.long)
    return model._build_X_from_edge_index(
        species_idx=species,
        pos=positions,
        edge_index=edge_index,
        ptr=ptr,
        device=positions.device,
    )


def test_x_is_symmetric_and_has_zero_row_sum(small_cpu_acks2):
    x_matrix = _small_x_matrix(small_cpu_acks2)

    assert torch.allclose(x_matrix, x_matrix.T, atol=1e-7, rtol=0.0)
    assert torch.allclose(x_matrix.sum(dim=1), torch.zeros(3), atol=1e-6, rtol=0.0)
    assert torch.allclose(x_matrix @ torch.ones(3), torch.zeros(3), atol=1e-6, rtol=0.0)


def test_kkt_solution_conserves_charge_and_zero_mean_potential(small_cpu_acks2):
    x_matrix = _small_x_matrix(small_cpu_acks2)
    c_matrix = torch.tensor(
        [[4.0, 0.2, 0.1], [0.2, 5.0, 0.3], [0.1, 0.3, 6.0]],
        dtype=torch.float32,
    )
    chi = torch.tensor([-0.4, 0.2, 0.1], dtype=torch.float32)
    total_charge = torch.tensor(0.7, dtype=torch.float32)

    charges, potentials = small_cpu_acks2._solve_acks2_one(
        c_matrix,
        x_matrix,
        chi,
        Q_tot=total_charge,
        V_tot=torch.tensor(0.0, dtype=torch.float32),
    )

    assert torch.allclose(charges.sum(), total_charge, atol=1e-5, rtol=0.0)
    assert torch.allclose(potentials.sum(), torch.tensor(0.0), atol=1e-5, rtol=0.0)
