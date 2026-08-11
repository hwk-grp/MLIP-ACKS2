"""Periodic QEq and ACKS2 layers based on Ewald summation."""

import math
from typing import List, Optional

import torch
import torch.nn.functional as F
from ase.data import covalent_radii
from e3nn.o3 import Irreps, Linear
from scipy import constants
from nequip.data import AtomicDataDict
from nequip.nn import GraphModuleMixin
from nequip.nn._electrostatic import (
    ACKS2_BETA_BASIS_NUM,
    ACKS2_BETA_NET_HIDDEN,
    ACKS2_ENV_RMAX,
)

from nequip.utils.batch_ops import bincount


class EwaldQeq(GraphModuleMixin, torch.nn.Module):
    """Periodic charge equilibration using QEq and Ewald summation."""

    def __init__(
        self,
        atomic_numbers: List[int],  # automatically passed from shared_params
        out_field: str = AtomicDataDict.ELECTROSTATIC_ENERGY_KEY,
        irreps_in=None,
        scale: float = 1.0,  # std of dataset, physical unit
    ):
        super().__init__()

        self.scale = scale
        self.out_field = out_field
        irreps_out = {
            self.out_field: Irreps("1x0e"),
            AtomicDataDict.CHARGES_KEY: Irreps("1x0e"),
        }
        self._init_irreps(
            irreps_in=irreps_in,
            required_irreps_in=[
                AtomicDataDict.POSITIONS_KEY,
                AtomicDataDict.NODE_FEATURES_KEY,
            ],
            irreps_out=irreps_out,
        )

        # Map each species index to its covalent radius.
        covalent_radii_for_atoms = covalent_radii[atomic_numbers]
        self.sigma = torch.tensor(covalent_radii_for_atoms)
        if len(atomic_numbers) == 1:
            self.sigma = torch.unsqueeze(self.sigma, 0)

        self.to_chi = Linear(
            irreps_in=irreps_in[AtomicDataDict.NODE_FEATURES_KEY],
            irreps_out=Irreps("1x0e"),
        )
        hardness_params = torch.ones(len(atomic_numbers))
        self.to_hardness = torch.nn.Parameter(data=hardness_params)

    def forward(self, data: AtomicDataDict.Type) -> AtomicDataDict.Type:
        device = data[AtomicDataDict.POSITIONS_KEY].device
        species_idx = data[AtomicDataDict.ATOM_TYPE_KEY]
        self.sigma = self.sigma.to(device)
        sigmas = torch.squeeze(self.sigma.to(device)[species_idx], dim=1)
        chi = self.to_chi(data[AtomicDataDict.NODE_FEATURES_KEY])  # (num_atoms, 1)
        data[AtomicDataDict.ELECTRONEGATIVITY_KEY] = chi
        # Squaring keeps the learned hardness positive.
        hardness = torch.square(self.to_hardness[species_idx])  # (num_atoms, )
        data[AtomicDataDict.HARDNESS_KEY] = hardness
        data = AtomicDataDict.with_batch(data)
        atom_counts = bincount(data[AtomicDataDict.BATCH_KEY])
        if torch.unique(atom_counts).numel() == 1:
            natoms = int(atom_counts[0])
            batch_size = int(torch.unique(data[AtomicDataDict.BATCH_KEY]).shape[0])
            # Use one dtype for the coefficient matrix and right-hand side.
            dtype = chi.dtype
            cell_batch = data[AtomicDataDict.CELL_KEY].view(batch_size, 3, 3).to(dtype)
            pos_batch = (
                data[AtomicDataDict.POSITIONS_KEY].view(batch_size, -1, 3).to(dtype)
            )
            coeffs = torch.ones(
                (batch_size, natoms + 1, natoms + 1), device=device, dtype=dtype
            )
            energy_matrices = torch.stack(
                [
                    ewald_bi.get_qeq_matrix(hardness_bi)
                    for (ewald_bi, hardness_bi) in zip(
                        [
                            EwaldAuxiliary(
                                cell=cell_bi,
                                pos=pos_bi,
                                sigmas=sigmas_bi,
                                point_charge=False,
                            )
                            for cell_bi, pos_bi, sigmas_bi in zip(
                                cell_batch, pos_batch, sigmas.view(batch_size, -1)
                            )
                        ],
                        [hardness_bi for hardness_bi in hardness.view(batch_size, -1)],
                    )
                ]
            )
            coeffs[:, :-1, :-1] = energy_matrices.to(dtype)
            coeffs[:, -1, -1] = 0.0
            rhs = torch.cat(
                (-chi.view(batch_size, -1), data[AtomicDataDict.TOTAL_CHARGE_KEY]),
                dim=-1,
            ).to(dtype)
            # Solve in float32 so lu_solve uses the same dtype during backpropagation.
            coeffs_f = coeffs.to(torch.float32)
            rhs_f = rhs.to(torch.float32)
            charges_and_lambda = torch.linalg.solve(coeffs_f, rhs_f).to(dtype)
            # Extract charges and electrostatic energy
            charges = charges_and_lambda[:, :-1]
            ele = [
                0.5
                * torch.sum(energy_matrix * charges_bi[:, None] * charges_bi[None, :])
                + torch.sum(charges_bi * chi_bi)
                for energy_matrix, charges_bi, chi_bi in zip(
                    energy_matrices, charges, chi
                )
            ]
            ele = [e_qeq_bi / self.scale for e_qeq_bi in ele]
            ele = torch.stack(ele)
            data[AtomicDataDict.CHARGES_KEY] = charges.reshape(batch_size * natoms, -1)

        else:
            ptr = data[AtomicDataDict.BATCH_PTR_KEY]
            batch_size = int(ptr.shape[0] - 1)
            ele = torch.zeros(batch_size, device=device)
            charges = []
            for bi in range(batch_size):
                cell_bi = data[AtomicDataDict.CELL_KEY][bi]
                pos_bi = data[AtomicDataDict.POSITIONS_KEY][ptr[bi] : ptr[bi + 1]]
                sigmas_bi = sigmas[int(ptr[bi]) : int(ptr[bi + 1])]
                ewald_bi = EwaldAuxiliary(
                    cell=cell_bi,
                    pos=pos_bi,
                    sigmas=sigmas_bi,
                    point_charge=False,
                )

                # coefficient matrix for Qeq
                hardness_bi = hardness[int(ptr[bi]) : int(ptr[bi + 1])]
                num_atoms_bi = int(ptr[bi + 1] - ptr[bi])
                dtype_bi = chi.dtype
                coeffs_bi = torch.ones(
                    (num_atoms_bi + 1, num_atoms_bi + 1), device=device, dtype=dtype_bi
                )
                energy_matrix_bi = ewald_bi.get_qeq_matrix(hardness_bi)
                coeffs_bi[:num_atoms_bi, :num_atoms_bi] = energy_matrix_bi.to(dtype_bi)
                coeffs_bi[-1, -1] = 0.0

                total_charge_bi = data[AtomicDataDict.TOTAL_CHARGE_KEY][bi]  # (1, 1)
                chi_bi = chi[int(ptr[bi]) : int(ptr[bi + 1])]
                rhs_bi = torch.cat([-chi_bi.squeeze(-1), total_charge_bi]).to(dtype_bi)

                # Solve in float32, then restore the model dtype.
                coeffs_f = coeffs_bi.to(torch.float32)
                rhs_f = rhs_bi.to(torch.float32)
                charges_and_lambda = (
                    torch.linalg.solve(
                        torch.unsqueeze(coeffs_f, dim=0), torch.unsqueeze(rhs_f, dim=0)
                    )
                    .squeeze(0)
                    .to(dtype_bi)
                )
                charges_bi = charges_and_lambda[:-1]  # (num_atoms_bi,)
                charges.append(charges_bi)

                e_qeq_bi = 0.5 * torch.sum(
                    energy_matrix_bi * charges_bi[:, None] * charges_bi[None, :]
                )
                e_qeq_bi += torch.sum(charges_bi * chi_bi)
                ele[bi] = e_qeq_bi / self.scale
            data[AtomicDataDict.CHARGES_KEY] = torch.cat(charges).unsqueeze(-1)

        data[self.out_field] = torch.unsqueeze(ele, dim=1)  # (batch_size, 1)
        return data


class EwaldACKS2(GraphModuleMixin, torch.nn.Module):
    """Periodic ACKS2 using Ewald summation for the Coulomb matrix."""

    def __init__(
        self,
        atomic_numbers: List[int],
        out_field: str = AtomicDataDict.ELECTROSTATIC_ENERGY_KEY,
        irreps_in=None,
        scale: float = 1.0,
        acks2_residual_alpha: float = 0.5,
    ):
        super().__init__()
        self.scale = scale
        self.out_field = out_field
        self.acks2_residual_alpha = float(acks2_residual_alpha)
        if self.acks2_residual_alpha < 0.0:
            raise ValueError("acks2_residual_alpha must be >= 0")
        self.acks2_beta_basis_num = ACKS2_BETA_BASIS_NUM
        self.acks2_env_rmax = ACKS2_ENV_RMAX

        local_irreps_in = {} if irreps_in is None else dict(irreps_in)
        local_irreps_in.setdefault(AtomicDataDict.EDGE_CELL_SHIFT_KEY, None)

        irreps_out = {
            self.out_field: Irreps("1x0e"),
            AtomicDataDict.CHARGES_KEY: Irreps("1x0e"),
            AtomicDataDict.POTENTIAL_FLUCTUATIONS_KEY: Irreps("1x0e"),
        }
        self._init_irreps(
            irreps_in=local_irreps_in,
            required_irreps_in=[
                AtomicDataDict.POSITIONS_KEY,
                AtomicDataDict.NODE_FEATURES_KEY,
                AtomicDataDict.TOTAL_CHARGE_KEY,
                AtomicDataDict.CELL_KEY,
                AtomicDataDict.EDGE_INDEX_KEY,
                AtomicDataDict.EDGE_CELL_SHIFT_KEY,
            ],
            irreps_out=irreps_out,
        )

        covalent_radii_for_atoms = covalent_radii[atomic_numbers]
        self.sigma = torch.tensor(
            covalent_radii_for_atoms, dtype=torch.get_default_dtype()
        )
        if len(atomic_numbers) == 1:
            self.sigma = torch.unsqueeze(self.sigma, 0)

        self.to_chi = Linear(
            irreps_in=local_irreps_in[AtomicDataDict.NODE_FEATURES_KEY],
            irreps_out=Irreps("1x0e"),
        )
        self.to_hardness = torch.nn.Parameter(torch.ones(len(atomic_numbers)))

        n_species = len(atomic_numbers)
        n_triu = n_species * (n_species + 1) // 2
        self.acks2_species_pair_log_scale = torch.nn.Parameter(
            torch.zeros(n_triu, dtype=torch.get_default_dtype())
        )

        atom_descriptor_dim = n_species * (1 + self.acks2_beta_basis_num)
        in_dim = 2 * atom_descriptor_dim + self.acks2_beta_basis_num
        self.beta_mlp = torch.nn.Sequential(
            torch.nn.Linear(in_dim, ACKS2_BETA_NET_HIDDEN),
            torch.nn.SiLU(),
            torch.nn.Linear(ACKS2_BETA_NET_HIDDEN, 1),
        )
        with torch.no_grad():
            last = self.beta_mlp[-1]
            if isinstance(last, torch.nn.Linear):
                last.weight.zero_()
                last.bias.zero_()

        m = self.acks2_beta_basis_num
        dtype = torch.get_default_dtype()
        env_centers = torch.linspace(0.0, self.acks2_env_rmax, m, dtype=dtype)
        self.register_buffer("beta_env_centers", env_centers)
        self.beta_env_width = float(self.acks2_env_rmax / max(m, 1))
        x_centers = torch.linspace(0.0, 1.0, m, dtype=dtype)
        self.register_buffer("beta_x_centers", x_centers)
        self.beta_x_width = float(1.0 / max(m, 1))

    def _species_pair_log_scale_for_pairs(
        self,
        species_idx: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
        *,
        dtype,
        device,
    ) -> torch.Tensor:
        n_species = int(self.sigma.numel())
        matrix = torch.zeros((n_species, n_species), device=device, dtype=dtype)
        triu = torch.triu_indices(n_species, n_species, device=device)
        values = self.acks2_species_pair_log_scale.to(device=device, dtype=dtype)
        matrix[triu[0], triu[1]] = values
        matrix = matrix + matrix.T - torch.diag(torch.diag(matrix))
        return matrix[species_idx[i].long(), species_idx[j].long()]

    def _beta_for_pairs(
        self,
        *,
        species_idx: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
        dtype,
        device,
        x: torch.Tensor,
        atom_env: torch.Tensor,
    ) -> torch.Tensor:
        log_value = self._species_pair_log_scale_for_pairs(
            species_idx, i, j, dtype=dtype, device=device
        )
        pair_in = self._species_rdf_pair_features(atom_env, species_idx, i, j, x)
        raw = self.beta_mlp(pair_in).squeeze(-1)
        residual = torch.tanh(raw)
        return torch.exp(log_value + self.acks2_residual_alpha * residual)

    @staticmethod
    def _gaussian_basis(
        r: torch.Tensor, centers: torch.Tensor, width: float
    ) -> torch.Tensor:
        w = torch.as_tensor(width, device=r.device, dtype=r.dtype).clamp_min(1e-8)
        c = centers.to(device=r.device, dtype=r.dtype)
        return torch.exp(-0.5 * ((r.unsqueeze(-1) - c) / w) ** 2)

    def _compute_species_rdf_from_edges(
        self,
        pos: torch.Tensor,
        species_idx: torch.Tensor,
        *,
        cell: torch.Tensor,
        edge_i: torch.Tensor,
        edge_j: torch.Tensor,
        edge_shift: torch.Tensor,
    ) -> torch.Tensor:
        n = int(pos.shape[0])
        n_species = int(self.sigma.numel())
        n_basis = self.acks2_beta_basis_num
        rho = torch.zeros((n, n_species, n_basis), device=pos.device, dtype=pos.dtype)
        if edge_i.numel() == 0:
            return rho.reshape(n, n_species * n_basis)

        dr = (
            pos[edge_j]
            + torch.matmul(edge_shift.to(device=pos.device, dtype=pos.dtype), cell)
            - pos[edge_i]
        )
        dist = torch.linalg.norm(dr, dim=-1)
        rmax_t = torch.as_tensor(
            self.acks2_env_rmax, device=pos.device, dtype=pos.dtype
        )
        inside = dist < rmax_t
        smooth_cutoff = torch.where(
            inside,
            0.5 * (torch.cos(math.pi * dist / rmax_t) + 1.0),
            torch.zeros_like(dist),
        )
        radial = self._gaussian_basis(dist, self.beta_env_centers, self.beta_env_width)
        radial = radial * smooth_cutoff.unsqueeze(-1)
        neighbor_species = F.one_hot(
            species_idx[edge_j].to(torch.long), num_classes=n_species
        ).to(dtype=pos.dtype)
        contributions = radial.unsqueeze(1) * neighbor_species.unsqueeze(-1)
        rho.index_add_(0, edge_i, contributions)
        return rho.reshape(n, n_species * n_basis)

    def _species_rdf_pair_features(
        self,
        atom_env: torch.Tensor,
        species_idx: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        n_species = int(self.sigma.numel())
        central_species = F.one_hot(
            species_idx.to(torch.long), num_classes=n_species
        ).to(dtype=atom_env.dtype)
        atom_descriptor = torch.cat([central_species, atom_env], dim=-1)
        ui = atom_descriptor[i]
        uj = atom_descriptor[j]
        distance_rbf = self._gaussian_basis(x, self.beta_x_centers, self.beta_x_width)
        return torch.cat([0.5 * (ui + uj), torch.abs(ui - uj), distance_rbf], dim=-1)

    def forward(self, data: AtomicDataDict.Type) -> AtomicDataDict.Type:
        data = AtomicDataDict.with_batch(data)
        device = data[AtomicDataDict.POSITIONS_KEY].device

        pos = data[AtomicDataDict.POSITIONS_KEY]
        species_idx = data[AtomicDataDict.ATOM_TYPE_KEY].squeeze(-1)
        edge_index_all = data[AtomicDataDict.EDGE_INDEX_KEY]
        edge_shift_all = data[AtomicDataDict.EDGE_CELL_SHIFT_KEY]
        ei_all = edge_index_all[0].long()
        ej_all = edge_index_all[1].long()

        node_features = data[AtomicDataDict.NODE_FEATURES_KEY]
        chi = self.to_chi(node_features).squeeze(-1)
        data[AtomicDataDict.ELECTRONEGATIVITY_KEY] = chi[:, None]

        hardness = torch.square(self.to_hardness[species_idx])
        data[AtomicDataDict.HARDNESS_KEY] = hardness

        sig_i_all = self.sigma.to(device=device, dtype=pos.dtype)[species_idx]
        ptr = data[AtomicDataDict.BATCH_PTR_KEY]
        batch_size = int(ptr.shape[0] - 1)

        q_list: List[torch.Tensor] = []
        v_list: List[torch.Tensor] = []
        ele = torch.zeros((batch_size,), device=device, dtype=chi.dtype)

        for bi in range(batch_size):
            s, e = int(ptr[bi]), int(ptr[bi + 1])
            n = e - s
            if n == 0:
                continue

            cell_bi = data[AtomicDataDict.CELL_KEY][bi].to(
                device=device, dtype=chi.dtype
            )
            pos_bi = pos[s:e].to(chi.dtype)
            chi_bi = chi[s:e]
            hardness_bi = hardness[s:e]
            sig_bi = sig_i_all[s:e]
            species_bi = species_idx[s:e]

            ewald_bi = EwaldAuxiliary(
                cell=cell_bi,
                pos=pos_bi,
                sigmas=sig_bi,
                point_charge=False,
            )

            Cb = ewald_bi.energy_matrix.to(dtype=chi.dtype) / self.scale
            Cb = Cb + torch.diag(hardness_bi.to(dtype=chi.dtype))

            emask = (ei_all >= s) & (ei_all < e) & (ej_all >= s) & (ej_all < e)
            local_i = (ei_all[emask] - s).long()
            local_j = (ej_all[emask] - s).long()
            local_shift = edge_shift_all[emask].to(device=device)
            Xb = self._build_X_pbc_from_edges(
                pos=pos_bi,
                cell=cell_bi,
                species_idx=species_bi,
                edge_i=local_i,
                edge_j=local_j,
                edge_shift=local_shift,
            ).to(dtype=chi.dtype)

            qb, vb = self._solve_acks2_one(
                Cb=Cb,
                Xb=Xb,
                chi_b=chi_bi,
                Q_tot=data[AtomicDataDict.TOTAL_CHARGE_KEY][bi].to(dtype=chi.dtype),
                V_tot=torch.zeros((), device=device, dtype=chi.dtype),
            )

            q_list.append(qb)
            v_list.append(vb)

            e_long_b = torch.dot(chi_bi, qb) + 0.5 * torch.dot(qb, Cb @ qb)
            e_short_b = torch.dot(vb, qb) + 0.5 * torch.dot(vb, Xb @ vb)
            ele[bi] = e_long_b + e_short_b

        q = torch.cat(q_list, dim=0)
        v = torch.cat(v_list, dim=0)

        data[AtomicDataDict.CHARGES_KEY] = q[:, None]
        data[AtomicDataDict.POTENTIAL_FLUCTUATIONS_KEY] = v[:, None]
        data[self.out_field] = ele[:, None]
        return data

    def _build_X_pbc_from_edges(
        self,
        *,
        pos: torch.Tensor,
        cell: torch.Tensor,
        species_idx: torch.Tensor,
        edge_i: torch.Tensor,
        edge_j: torch.Tensor,
        edge_shift: torch.Tensor,
    ) -> torch.Tensor:
        n = pos.shape[0]
        device = pos.device
        dtype = pos.dtype
        X = torch.zeros((n, n), device=device, dtype=dtype)
        if edge_i.numel() == 0:
            return X

        atom_env = self._compute_species_rdf_from_edges(
            pos,
            species_idx,
            cell=cell,
            edge_i=edge_i,
            edge_j=edge_j,
            edge_shift=edge_shift,
        )

        swap = edge_i > edge_j
        i = torch.where(swap, edge_j, edge_i).long()
        j = torch.where(swap, edge_i, edge_j).long()
        shift = torch.where(swap.unsqueeze(-1), -edge_shift, edge_shift)
        keep = i < j
        if not torch.any(keep):
            return X
        i = i[keep]
        j = j[keep]
        shift = shift[keep]

        dr = pos[j] + torch.matmul(shift.to(device=device, dtype=dtype), cell) - pos[i]
        rij = torch.linalg.norm(dr, dim=-1).clamp(min=1e-8)

        lin = i * n + j
        u, inv = torch.unique(lin, return_inverse=True)
        if hasattr(torch.Tensor, "scatter_reduce_"):
            inf = torch.tensor(
                torch.finfo(rij.dtype).max, device=device, dtype=rij.dtype
            )
            min_r = torch.full((u.numel(),), inf, device=device, dtype=rij.dtype)
            min_r.scatter_reduce_(0, inv, rij, reduce="amin", include_self=True)
            close = torch.isclose(rij, min_r[inv], rtol=0.0, atol=1e-12)
            idx = torch.arange(rij.numel(), device=device, dtype=torch.long)
            sentinel = torch.full_like(idx, rij.numel())
            candidate = torch.where(close, idx, sentinel)
            first = torch.full(
                (u.numel(),), rij.numel(), device=device, dtype=torch.long
            )
            first.scatter_reduce_(0, inv, candidate, reduce="amin", include_self=True)
            keep = idx == first[inv]
        else:
            keep = torch.zeros_like(rij, dtype=torch.bool)
            for gi in range(int(u.numel())):
                ids = torch.nonzero(inv == gi, as_tuple=False).squeeze(-1)
                keep[ids[torch.argmin(rij[ids])]] = True
        i = i[keep]
        j = j[keep]
        rij = rij[keep]

        rcut_ij = torch.full_like(rij, self.acks2_env_rmax)
        mask = rij < rcut_ij
        if not torch.any(mask):
            return X
        i = i[mask]
        j = j[mask]
        x = (rij[mask] / rcut_ij[mask]).clamp(min=0.0, max=1.0)

        beta_ij = self._beta_for_pairs(
            species_idx=species_idx,
            i=i,
            j=j,
            dtype=dtype,
            device=device,
            x=x,
            atom_env=atom_env,
        )
        off = beta_ij * (1.0 - x) ** 2
        X[i, j] = off.to(dtype=dtype)
        X[j, i] = off.to(dtype=dtype)

        row_sum = X.sum(dim=1)
        X.fill_diagonal_(0.0)
        X = X + torch.diag(-row_sum)
        return X

    def _solve_acks2_one(
        self,
        Cb: torch.Tensor,
        Xb: torch.Tensor,
        chi_b: torch.Tensor,
        Q_tot: torch.Tensor,
        V_tot: torch.Tensor,
    ):
        n = chi_b.shape[0]
        I = torch.eye(n, device=chi_b.device, dtype=chi_b.dtype)
        ones = torch.ones((n,), device=chi_b.device, dtype=chi_b.dtype)

        A = torch.zeros((2 * n + 2, 2 * n + 2), device=chi_b.device, dtype=chi_b.dtype)
        A[:n, :n] = Cb
        A[:n, n : 2 * n] = I
        A[:n, 2 * n] = ones
        A[n : 2 * n, :n] = I
        A[n : 2 * n, n : 2 * n] = Xb
        A[n : 2 * n, 2 * n + 1] = ones
        A[2 * n, :n] = ones
        A[2 * n + 1, n : 2 * n] = ones

        b = torch.zeros((2 * n + 2,), device=chi_b.device, dtype=chi_b.dtype)
        b[:n] = -chi_b
        b[2 * n] = Q_tot
        b[2 * n + 1] = V_tot

        dtype_out = b.dtype
        A32 = A.to(torch.float32)
        b32 = b.to(torch.float32)
        sol32 = torch.linalg.solve(A32.unsqueeze(0), b32.unsqueeze(0)).squeeze(0)
        sol = sol32.to(dtype_out)
        return sol[:n], sol[n : 2 * n]


class EwaldAuxiliary:
    """
    Parameters
    ----------
    cell: (3, 3)
        cell[i] is the i-th lattice vector
    pos: (num_atoms, 3)
    sigmas: (num_atoms, 1)
        sigmas[i] is the width of the gaussian of the i-th atom
        if point_charge=True, sigmas=None is permitted.
    eta: width of screening gaussian
    cutoff_real: cutoff radius for real part
    cutoff_recip: cutoff radius for reciprocal part
    point_charge: iff true, width of gaussian charges `sigmas` are ignored
    eps: small epsilon to avoid zero division
    """

    def __init__(
        self,
        cell: torch.Tensor,
        pos: torch.Tensor,
        sigmas: torch.Tensor,  # Optional[torch.Tensor] = None,
        eta: Optional[float] = None,
        cutoff_real: Optional[float] = None,
        cutoff_recip: Optional[float] = None,
        accuracy: float = torch.tensor(1e-8),
        point_charge: bool = True,
        eps: float = 1e-8,
    ):
        self.cell = cell
        self.volume = torch.abs(
            torch.det(self.cell)
        )  # self.volume = torch.abs(torch.dot(self.cell[0], torch.cross(self.cell[1], self.cell[2])))

        self.pos = pos
        self.sigmas = sigmas

        self.eta = (
            torch.tensor(eta)
            if eta is not None
            else ((self.volume**2 / self.pos.shape[0]) ** (1 / 6))
            / torch.sqrt(2.0 * torch.tensor(math.pi))
        )
        self.cutoff_real = (
            torch.tensor(cutoff_real)
            if cutoff_real is not None
            else torch.sqrt(-2.0 * torch.log(accuracy)) * self.eta
        )
        self.cutoff_recip = (
            torch.tensor(cutoff_recip)
            if cutoff_recip is not None
            else torch.sqrt(-2.0 * torch.log(accuracy)) / self.eta
        )

        self.point_charge = point_charge
        self.eps = eps

        # precompute energy matrices
        e_real_matrix = self._calc_real_energy_matrix()
        e_recip_matrix = self._calc_reciprocal_energy_matrix()
        e_self_matrix = self._calc_self_energy_matrix()
        self._e_total_matrix = e_real_matrix + e_recip_matrix + e_self_matrix

    @property
    def num_atoms(self):
        return self.pos.shape[0]

    @property
    def energy_matrix(self):
        """
        total energy matrix e_{ij}
        Ewald summation is obtained by `0.5 * sum_{i,j} e_{ij} q_{i} q_{j}`
        """
        return self._e_total_matrix

    def get_qeq_matrix(self, hardness):
        """
        return energy matrix with hardness term

        Parameters
        ----------
        hardness: (num_atoms, 1)
        """
        assert hardness.shape[0] == self.num_atoms
        mat = torch.clone(self.energy_matrix)
        mat += torch.diag(torch.squeeze(hardness))
        return mat

    def calc_energy(self, charges: torch.Tensor):
        """
        Calculate electrostatic energy by Ewald summation

        Parameters
        ----------
        charges: (num_atoms, 1)
        """
        e_total = 0.5 * torch.sum(
            self.energy_matrix * charges[:, None] * charges[None, :]
        )
        return e_total

    def _calc_real_energy_matrix(self):
        """
        Calculate real-space-part energy in atomic unit
        """
        # calculate length between atoms `i` and `j` with `shift`
        shifts = get_shifts_within_cutoff(
            self.cell, self.cutoff_real
        )  # (num_shifts, 3)
        # disps_ij[i, j, :] is displacement vector r_{ij}
        disps_ij = self.pos[None, :, :] - self.pos[:, None, :]
        disps = (
            disps_ij[None, :, :, :]
            + torch.matmul(shifts.to(self.cell.dtype), self.cell)[:, None, None, :]
        )
        distances_all = torch.linalg.norm(
            disps, dim=-1
        )  # (num_shifts, num_atoms, num_atoms)

        # retrieve pairs whose length are shorter than cutoff
        within_cutoff = (distances_all > self.eps) & (distances_all < self.cutoff_real)
        distances = distances_all[within_cutoff]

        e_real_matrix_aug = torch.zeros_like(distances_all)
        e_real_matrix_aug[within_cutoff] = torch.erfc(
            distances / (math.sqrt(2) * self.eta)
        )
        if not self.point_charge:
            gammas_all = torch.sqrt(
                # torch.square(self.sigmas[:, None]) + torch.square(self.sigmas[None, :])
                torch.square(self.sigmas.unsqueeze(1))
                + torch.square(self.sigmas.unsqueeze(0))
            )
            gammas = torch.broadcast_to(gammas_all, distances_all.shape)[within_cutoff]
            e_real_matrix_aug[within_cutoff] -= torch.erfc(
                distances / (math.sqrt(2) * gammas)
            )
        e_real_matrix_aug[within_cutoff] /= distances
        e_real_matrix = (
            1e10
            * constants.e
            / (4.0 * math.pi * constants.epsilon_0)
            * torch.sum(e_real_matrix_aug, dim=0)
        )  # sum over shifts
        return e_real_matrix

    def _calc_reciprocal_energy_matrix(self):
        # calculate reciprocal points
        recip = get_reciprocal_vectors(self.cell)
        shifts = get_shifts_within_cutoff(recip, self.cutoff_recip)  # (num_shifts, 3)
        ks_all = torch.matmul(shifts.to(recip), recip)
        length_all = torch.linalg.norm(ks_all, dim=-1)  # (num_shifts, )

        # retrieve reciprocal points whose length are shorter than cutoff
        within_cutoff = (length_all > self.eps) & (length_all < self.cutoff_recip)
        ks = ks_all[within_cutoff]
        length = length_all[within_cutoff]
        # disps_ij[i, j, :] is displacement vector r_{ij}, (num_atoms, num_atoms, 3)
        disps_ij = self.pos[None, :, :] - self.pos[:, None, :]
        phases = torch.sum(ks[:, None, None, :] * disps_ij[None, :, :, :], dim=-1)

        e_recip_matrix_aug = (
            torch.cos(phases)
            * torch.exp(-0.5 * torch.square(self.eta * length[:, None, None]))
            / torch.square(length[:, None, None])
        )
        e_recip_matrix = (
            1e10
            * constants.e
            / (4.0 * math.pi * constants.epsilon_0)  # coulomb_factor
            * 4.0
            * math.pi
            / self.volume
            * torch.sum(e_recip_matrix_aug, dim=0)
        )
        return e_recip_matrix

    def _calc_self_energy_matrix(self):
        device = self.pos.device
        diag = (
            -math.sqrt(2.0 / math.pi)
            / self.eta
            * torch.ones(self.num_atoms, device=device)
        )
        if not self.point_charge:
            diag += 1.0 / (math.sqrt(math.pi) * self.sigmas.flatten())
        e_self_matrix = (
            1e10
            * constants.e
            / (4.0 * math.pi * constants.epsilon_0)
            * torch.diag(diag)
        )
        return e_self_matrix


def get_reciprocal_vectors(cell):
    """
    Return reciprocal vectors of `cell`.
    Let the returned matrix be recip, dot(cell[i, :], recip[j, :]) = 2 * pi * (i == j)
    """
    recip = 2 * math.pi * torch.transpose(torch.linalg.inv(cell), 0, 1)
    return recip


def get_shifts_within_cutoff(cell, cutoff):
    """
    Return all shifts required to search for atoms within cutoff
    """
    device = cell.device

    # projected length for three planes
    proj = torch.zeros(3, device=device, dtype=cell.dtype)
    nx = torch.linalg.cross(cell[1], cell[2])
    ny = torch.linalg.cross(cell[2], cell[0])
    nz = torch.linalg.cross(cell[0], cell[1])
    proj[0] = torch.dot(cell[0], nx / torch.linalg.norm(nx))
    proj[1] = torch.dot(cell[1], ny / torch.linalg.norm(ny))
    proj[2] = torch.dot(cell[2], nz / torch.linalg.norm(nz))

    shift = torch.ceil(cutoff / torch.abs(proj))
    n0, n1, n2 = int(shift[0].item()), int(shift[1].item()), int(shift[2].item())
    grid = torch.cartesian_prod(
        torch.arange(-n0, n0 + 1, device=device, dtype=torch.long),
        torch.arange(-n1, n1 + 1, device=device, dtype=torch.long),
        torch.arange(-n2, n2 + 1, device=device, dtype=torch.long),
    )

    return grid
