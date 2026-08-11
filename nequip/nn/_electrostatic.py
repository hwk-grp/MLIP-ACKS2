"""Nonperiodic QEq and ACKS2 charge-equilibration layers."""

import logging
import math
from typing import List

import torch
import torch.nn.functional as F
from ase.data import covalent_radii
from e3nn.o3 import Irreps, Linear
from torch_scatter import scatter
from nequip.data import AtomicDataDict
from nequip.nn import GraphModuleMixin


# e^2 / (4 pi epsilon_0), converted to eV Å.
COULOMB_FACTOR = 14.399645478425668  # eV.ang
ACKS2_BETA_BASIS_NUM = 8
ACKS2_ENV_RMAX = 5.0
ACKS2_BETA_NET_HIDDEN = 64


class Qeq(GraphModuleMixin, torch.nn.Module):
    """Nonperiodic charge equilibration using QEq."""

    def __init__(
        self,
        atomic_numbers: List[int],  # automatically passed from shared_params
        out_field: str = AtomicDataDict.ELECTROSTATIC_ENERGY_KEY,
        irreps_in=None,
        pbc: bool = False,
        scale: float = 1.0,  # std of energy in dataset, eV unit
    ):
        super().__init__()

        self.pbc = pbc
        if self.pbc:
            raise NotImplementedError(
                "QEq is only implemented for nonperiodic systems in this layer."
            )

        self.scale = scale
        self.scaled_coulomb_factor = COULOMB_FACTOR / self.scale  # dimensionless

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

        self.to_chi = Linear(
            irreps_in=irreps_in[AtomicDataDict.NODE_FEATURES_KEY],
            irreps_out=Irreps("1x0e"),
        )
        hardness_params = torch.ones(len(atomic_numbers))
        self.to_hardness = torch.nn.Parameter(data=hardness_params)

    def forward(self, data: AtomicDataDict.Type) -> AtomicDataDict.Type:
        chi = self.to_chi(data[AtomicDataDict.NODE_FEATURES_KEY])  # (num_atoms, 1)
        species_idx = data[AtomicDataDict.ATOM_TYPE_KEY]
        # Squaring keeps the learned hardness positive.
        data[AtomicDataDict.HARDNESS_KEY] = torch.square(self.to_hardness[species_idx])
        data = AtomicDataDict.with_batch(data)

        pos = data[AtomicDataDict.POSITIONS_KEY]  # (num_atoms, 3)
        pair_indices, pair_batch_indices = get_pair_indices_within_batch(
            data[AtomicDataDict.BATCH_PTR_KEY], pos
        )
        dists = torch.pairwise_distance(
            pos[pair_indices[0].long()],
            pos[pair_indices[1].long()],
            eps=1e-6,
            keepdim=False,
        )
        device = pos.device

        num_atoms = pos.shape[0]
        coeffs = torch.zeros((num_atoms, num_atoms), device=device)
        sigmas = self.sigma.to(device=device, dtype=pos.dtype)[
            species_idx
        ]  # (num_atoms, )
        gammas = torch.sqrt(
            sigmas[pair_indices[0].long()] ** 2 + sigmas[pair_indices[1].long()] ** 2
        )
        coeffs[pair_indices[0].long(), pair_indices[1].long()] += (
            self.scaled_coulomb_factor
            * torch.erf(dists / math.sqrt(2.0) / gammas.flatten())
            / dists
        )

        coeffs += torch.transpose(coeffs, 0, 1).clone()
        coeffs += torch.diag(
            data[AtomicDataDict.HARDNESS_KEY]
            + self.scaled_coulomb_factor / (math.sqrt(math.pi) * sigmas)
        )

        ptr = data[AtomicDataDict.BATCH_PTR_KEY]
        batch_size = ptr.shape[0] - 1
        charges = []
        for bi in range(batch_size):
            num_atoms_bi = int(ptr[bi + 1]) - int(ptr[bi])
            coeffs_bi = torch.ones((num_atoms_bi + 1, num_atoms_bi + 1), device=device)
            coeffs_bi[:num_atoms_bi, :num_atoms_bi] = coeffs[
                ptr[bi] : ptr[bi + 1], ptr[bi] : ptr[bi + 1]
            ]
            coeffs_bi[-1, -1] = 0.0

            if not getattr(self, "_qeq_matrix_size_logged", False):
                r, c = coeffs_bi.size(0), coeffs_bi.size(1)
                logging.getLogger(__name__).info(f"Qeq linear system size: {r} x {c}")
                self._qeq_matrix_size_logged = True

            total_charge_bi = data[AtomicDataDict.TOTAL_CHARGE_KEY][bi]  # (1, 1)
            rhs_bi = torch.cat(
                [-chi[ptr[bi] : ptr[bi + 1]].squeeze(-1), total_charge_bi]
            )

            # MAGMA's batched DGESV is faster for small matrices (n < 2048).
            charges_and_lambda = torch.linalg.solve(
                torch.unsqueeze(coeffs_bi.to(rhs_bi.dtype), dim=0),
                torch.unsqueeze(rhs_bi, dim=0),
            )
            charges_bi = torch.squeeze(charges_and_lambda, dim=0)[
                :-1
            ]  # (num_atoms_bi, 1)
            charges.append(charges_bi)

        charges = torch.cat(charges).unsqueeze(-1)  # (num_atoms, 1)
        data[AtomicDataDict.CHARGES_KEY] = charges

        # energy expression
        e_qeq = self._calc_qeq_energy(
            coeffs,
            chi,
            charges,
            pair_indices,
            pair_batch_indices,
            data[AtomicDataDict.BATCH_KEY],
        )
        data[self.out_field] = e_qeq

        return data

    def _calc_qeq_energy(
        self, coeffs, chi, charges, pair_indices, pair_batch_indices, batch
    ):
        """
        Calculate Qeq-electrostatic energy

        Parameters
        ----------
        coeffs: (num_atoms, num_atoms) coefficient matrix of Qeq
        chi: (num_atoms, 1) electronegativity of atoms
        charges: (num_atoms, 1) atomic charges
        pair_indices:
        pair_batch_indices:
        batch: data['batch']

        Returns
        -------
        e_qeq: (batch_size, 1)
        """
        e_qeq_pair = (
            coeffs[pair_indices[0].long(), pair_indices[1].long()][:, None]
            * charges[pair_indices[0].long()]
            * charges[pair_indices[1].long()]
        )
        e_qeq = scatter(
            e_qeq_pair, pair_batch_indices, dim=0, reduce="sum"
        )  # (batch_size, 1)
        e_qeq_self = chi * charges + 0.5 * torch.diagonal(coeffs)[
            :, None
        ] * torch.square(charges)
        e_qeq += scatter(e_qeq_self, batch, dim=0, reduce="sum")
        return e_qeq


class ACKS2(GraphModuleMixin, torch.nn.Module):
    """Atom-condensed Kohn-Sham DFT approximated to second order."""

    def __init__(
        self,
        atomic_numbers: List[int],  # automatically passed from shared_params
        out_field: str = AtomicDataDict.ELECTROSTATIC_ENERGY_KEY,
        irreps_in=None,
        pbc: bool = False,
        scale: float = 1.0,
        acks2_residual_alpha: float = 0.5,
    ):
        super().__init__()
        if pbc:
            raise NotImplementedError("ACKS2 pbc not implemented (yet).")

        self.scale = scale
        self.scaled_coulomb_factor = COULOMB_FACTOR / self.scale
        self.out_field = out_field
        self.acks2_residual_alpha = float(acks2_residual_alpha)
        if self.acks2_residual_alpha < 0.0:
            raise ValueError("acks2_residual_alpha must be >= 0")
        self.acks2_beta_basis_num = ACKS2_BETA_BASIS_NUM
        self.acks2_env_rmax = ACKS2_ENV_RMAX

        irreps_out = {
            self.out_field: Irreps("1x0e"),
            AtomicDataDict.CHARGES_KEY: Irreps("1x0e"),
            AtomicDataDict.POTENTIAL_FLUCTUATIONS_KEY: Irreps("1x0e"),
        }
        self._init_irreps(
            irreps_in=irreps_in,
            required_irreps_in=[
                AtomicDataDict.POSITIONS_KEY,
                AtomicDataDict.NODE_FEATURES_KEY,
                AtomicDataDict.TOTAL_CHARGE_KEY,
                AtomicDataDict.EDGE_INDEX_KEY,
            ],
            irreps_out=irreps_out,
        )

        covalent_radii_for_atoms = covalent_radii[atomic_numbers]
        self.sigma = torch.tensor(
            covalent_radii_for_atoms, dtype=torch.get_default_dtype()
        )

        self.to_chi = Linear(
            irreps_in=irreps_in[AtomicDataDict.NODE_FEATURES_KEY],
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
        """Return symmetric log a_{Z_i Z_j} values for selected pairs."""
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
            species_idx,
            i,
            j,
            dtype=dtype,
            device=device,
        )
        pair_in = self._species_rdf_pair_features(
            atom_env,
            species_idx,
            i,
            j,
            x,
            distance_centers=self.beta_x_centers,
            distance_width=self.beta_x_width,
            n_species=int(self.sigma.numel()),
        )
        raw = self.beta_mlp(pair_in).squeeze(-1)
        residual = torch.tanh(raw)
        return torch.exp(log_value + self.acks2_residual_alpha * residual)

    @staticmethod
    def _gaussian_basis(
        r: torch.Tensor, centers: torch.Tensor, width: float
    ) -> torch.Tensor:
        """Expand scalar distances into Gaussian radial features. Returns (..., M)."""
        w = torch.as_tensor(width, device=r.device, dtype=r.dtype).clamp_min(1e-8)
        c = centers.to(device=r.device, dtype=r.dtype)
        return torch.exp(-0.5 * ((r.unsqueeze(-1) - c) / w) ** 2)

    @staticmethod
    def _species_resolved_rdf(
        pos: torch.Tensor,
        species_idx: torch.Tensor,
        ptr: torch.Tensor,
        *,
        centers: torch.Tensor,
        width: float,
        rmax: float,
        n_species: int,
    ) -> torch.Tensor:
        """Smooth species-resolved radial density, flattened to (N, S*M)."""
        n_atoms = int(pos.shape[0])
        n_basis = int(centers.numel())
        rho = torch.zeros(
            (n_atoms, n_species, n_basis), device=pos.device, dtype=pos.dtype
        )
        centers = centers.to(device=pos.device, dtype=pos.dtype)
        width_t = torch.as_tensor(width, device=pos.device, dtype=pos.dtype).clamp_min(
            1e-8
        )
        rmax_t = torch.as_tensor(rmax, device=pos.device, dtype=pos.dtype)

        for bi in range(int(ptr.numel() - 1)):
            start = int(ptr[bi].item())
            stop = int(ptr[bi + 1].item())
            n = stop - start
            if n <= 1:
                continue

            frame_pos = pos[start:stop]
            diff = frame_pos[:, None, :] - frame_pos[None, :, :]
            dist2 = (diff * diff).sum(dim=-1)
            dist2 = dist2 + torch.eye(n, device=pos.device, dtype=pos.dtype) * (
                (rmax_t + 1.0) ** 2
            )
            dist = dist2.sqrt()

            inside = dist < rmax_t
            smooth_cutoff = torch.where(
                inside,
                0.5 * (torch.cos(math.pi * dist / rmax_t) + 1.0),
                torch.zeros_like(dist),
            )
            radial = torch.exp(-0.5 * ((dist.unsqueeze(-1) - centers) / width_t) ** 2)
            radial = radial * smooth_cutoff.unsqueeze(-1)

            neighbor_species = F.one_hot(
                species_idx[start:stop].to(torch.long), num_classes=n_species
            ).to(dtype=pos.dtype)
            rho[start:stop] = torch.einsum("ijm,js->ism", radial, neighbor_species)

        return rho.reshape(n_atoms, n_species * n_basis)

    @staticmethod
    def _species_rdf_pair_features(
        atom_env: torch.Tensor,
        species_idx: torch.Tensor,
        i: torch.Tensor,
        j: torch.Tensor,
        x: torch.Tensor,
        *,
        distance_centers: torch.Tensor,
        distance_width: float,
        n_species: int,
    ) -> torch.Tensor:
        """Symmetric RDF pair descriptor for species_pair_rdf_residual."""
        central_species = F.one_hot(
            species_idx.to(torch.long), num_classes=n_species
        ).to(dtype=atom_env.dtype)
        atom_descriptor = torch.cat([central_species, atom_env], dim=-1)
        ui = atom_descriptor[i]
        uj = atom_descriptor[j]
        distance_rbf = ACKS2._gaussian_basis(x, distance_centers, distance_width)
        return torch.cat([0.5 * (ui + uj), torch.abs(ui - uj), distance_rbf], dim=-1)

    def _compute_species_rdf(
        self,
        pos: torch.Tensor,
        species_idx: torch.Tensor,
        ptr: torch.Tensor,
    ) -> torch.Tensor:
        return self._species_resolved_rdf(
            pos,
            species_idx,
            ptr,
            centers=self.beta_env_centers,
            width=self.beta_env_width,
            rmax=self.acks2_env_rmax,
            n_species=int(self.sigma.numel()),
        )

    def forward(self, data: AtomicDataDict.Type) -> AtomicDataDict.Type:
        data = AtomicDataDict.with_batch(data)
        device = data[AtomicDataDict.POSITIONS_KEY].device

        pos = data[AtomicDataDict.POSITIONS_KEY]
        species_idx = data[AtomicDataDict.ATOM_TYPE_KEY].squeeze(-1)
        node_features = data[AtomicDataDict.NODE_FEATURES_KEY]
        edge_index = data[AtomicDataDict.EDGE_INDEX_KEY]

        chi = self.to_chi(node_features).squeeze(-1)  # (N,)
        hardness = torch.square(self.to_hardness[species_idx])  # (N,)
        data[AtomicDataDict.HARDNESS_KEY] = hardness

        ptr = data[AtomicDataDict.BATCH_PTR_KEY]
        pair_idx, pair_b = get_pair_indices_within_batch(ptr, pos)
        rij = torch.pairwise_distance(pos[pair_idx[0]], pos[pair_idx[1]], eps=1e-6)

        C = self._build_C(pos, species_idx, pair_idx, rij, device, hardness)

        X = self._build_X_from_edge_index(
            species_idx=species_idx,
            pos=pos,
            edge_index=edge_index,
            ptr=ptr,
            device=device,
        )

        q_list, v_list = [], []
        batch_size = ptr.shape[0] - 1
        Vtot = torch.zeros((batch_size,), device=device, dtype=chi.dtype)

        for bi in range(batch_size):
            s, e = int(ptr[bi]), int(ptr[bi + 1])

            Cb = C[s:e, s:e]
            Xb = X[s:e, s:e]

            qb, vb = self._solve_acks2_one(
                Cb,
                Xb,
                chi[s:e],
                Q_tot=data[AtomicDataDict.TOTAL_CHARGE_KEY][bi].to(chi.dtype),
                V_tot=Vtot[bi],
            )
            q_list.append(qb)
            v_list.append(vb)

        q = torch.cat(q_list, dim=0)
        v = torch.cat(v_list, dim=0)

        data[AtomicDataDict.CHARGES_KEY] = q[:, None]
        data[AtomicDataDict.POTENTIAL_FLUCTUATIONS_KEY] = v[:, None]

        e = self._calc_acks2_energy(
            C, X, chi, q, v, pair_idx, pair_b, data[AtomicDataDict.BATCH_KEY]
        )
        data[self.out_field] = e
        return data

    def _build_C(self, pos, species_idx, pair_idx, rij, device, hardness):
        N = pos.shape[0]
        C = torch.zeros((N, N), device=device, dtype=pos.dtype)
        sig_i = self.sigma.to(device=device, dtype=pos.dtype)[species_idx]

        gamma = torch.sqrt(sig_i[pair_idx[0]] ** 2 + sig_i[pair_idx[1]] ** 2)
        val = self.scaled_coulomb_factor * torch.erf(rij / math.sqrt(2.0) / gamma) / rij

        C[pair_idx[0], pair_idx[1]] += val
        C = C + C.T

        self_term = self.scaled_coulomb_factor / (math.sqrt(math.pi) * sig_i)
        C = C + torch.diag(hardness + self_term)
        return C

    def _build_X_from_edge_index(
        self,
        *,
        species_idx: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        ptr: torch.Tensor,
        device,
    ) -> torch.Tensor:
        N = species_idx.shape[0]
        X = torch.zeros((N, N), device=device, dtype=pos.dtype)
        if edge_index.numel() == 0:
            return X

        ei = edge_index[0].long()
        ej = edge_index[1].long()

        i = torch.minimum(ei, ej)
        j = torch.maximum(ei, ej)
        keep = i < j
        if not torch.any(keep):
            return X
        i = i[keep]
        j = j[keep]

        lin = i * N + j
        lin = torch.unique(lin)
        i = (lin // N).long()
        j = (lin % N).long()

        rij = torch.linalg.norm(pos[j] - pos[i], dim=-1).clamp(min=1e-8)
        rcut_ij = torch.full_like(rij, self.acks2_env_rmax)

        mask = rij < rcut_ij
        if not torch.any(mask):
            return X
        i = i[mask]
        j = j[mask]
        x = (rij[mask] / rcut_ij[mask]).clamp(min=0.0, max=1.0)

        atom_env = self._compute_species_rdf(pos, species_idx, ptr)
        beta_ij = self._beta_for_pairs(
            species_idx=species_idx,
            i=i,
            j=j,
            dtype=pos.dtype,
            device=device,
            x=x,
            atom_env=atom_env,
        )
        off = beta_ij * (1.0 - x) ** 2
        X[i, j] = off
        X[j, i] = off

        row_sum = X.sum(dim=1)
        X.fill_diagonal_(0.0)
        X = X + torch.diag(-row_sum)
        return X

    def _solve_acks2_one(self, C, X, chi, Q_tot, V_tot):
        n = chi.shape[0]
        I = torch.eye(n, device=chi.device, dtype=chi.dtype)
        ones = torch.ones((n,), device=chi.device, dtype=chi.dtype)

        A = torch.zeros((2 * n + 2, 2 * n + 2), device=chi.device, dtype=chi.dtype)

        A[:n, :n] = C
        A[:n, n : 2 * n] = I
        A[:n, 2 * n] = ones

        A[n : 2 * n, :n] = I
        A[n : 2 * n, n : 2 * n] = X
        A[n : 2 * n, 2 * n + 1] = ones

        A[2 * n, :n] = ones
        A[2 * n + 1, n : 2 * n] = ones

        if not getattr(self, "_acks2_matrix_size_logged", False):
            r, c = A.size(0), A.size(1)
            logging.getLogger(__name__).info(f"ACKS2 linear system size: {r} x {c}")
            self._acks2_matrix_size_logged = True

        b = torch.zeros((2 * n + 2,), device=chi.device, dtype=chi.dtype)
        b[:n] = -chi
        b[2 * n] = Q_tot
        b[2 * n + 1] = V_tot

        dtype_out = b.dtype
        A32 = A.to(torch.float32)
        b32 = b.to(torch.float32)
        sol32 = torch.linalg.solve(A32.unsqueeze(0), b32.unsqueeze(0)).squeeze(0)
        sol = sol32.to(dtype_out)
        return sol[:n], sol[n : 2 * n]

    def _calc_acks2_energy(self, C, X, chi, q, v, pair_idx, pair_b, batch):
        e_pair_q = C[pair_idx[0], pair_idx[1]] * q[pair_idx[0]] * q[pair_idx[1]]
        e_q = scatter(e_pair_q[:, None], pair_b, dim=0, reduce="sum")
        e_q_self = (chi * q + 0.5 * torch.diagonal(C) * q * q)[:, None]
        e_q = e_q + scatter(e_q_self, batch, dim=0, reduce="sum")

        e_vq = (v * q)[:, None]
        e_vq = scatter(e_vq, batch, dim=0, reduce="sum")

        e_pair_v = X[pair_idx[0], pair_idx[1]] * v[pair_idx[0]] * v[pair_idx[1]]
        e_v = scatter(e_pair_v[:, None], pair_b, dim=0, reduce="sum")
        e_v_self = (0.5 * torch.diagonal(X) * v * v)[:, None]
        e_v = e_v + scatter(e_v_self, batch, dim=0, reduce="sum")

        return e_q + e_vq + e_v


def get_pair_indices_within_batch(ptr, pos):
    device = pos.device
    batch_size = ptr.shape[0] - 1
    pair_indices_list = []  # node indices for each pair
    batch_indices_list = []  # pair index to batch index
    for bi in range(batch_size):
        num_atoms_bi = ptr[bi + 1] - ptr[bi]
        # off-diagonal triangular indices
        indices_bi = (
            torch.triu_indices(num_atoms_bi, num_atoms_bi, offset=1, device=device)
            + ptr[bi]
        )
        pair_indices_list.append(indices_bi)
        batch_indices_list.append(torch.tensor([bi]).repeat(indices_bi.shape[1]))
    pair_indices = torch.cat(pair_indices_list, dim=1)
    batch_indices = torch.cat(batch_indices_list, dim=0).to(device)
    return pair_indices, batch_indices


class SumEnergies(GraphModuleMixin, torch.nn.Module):
    def __init__(
        self,
        input_fields: List[str],
        out_field: str = AtomicDataDict.TOTAL_ENERGY_KEY,
        irreps_in=None,
    ):
        super().__init__()

        self.input_fields = input_fields
        self.out_field = out_field
        irreps_out = {self.out_field: irreps_in[self.out_field]}
        self._init_irreps(
            irreps_in=irreps_in,
            required_irreps_in=[
                self.out_field,
            ]
            + input_fields,
            irreps_out=irreps_out,
        )

    def forward(self, data: AtomicDataDict.Type) -> AtomicDataDict.Type:
        total = torch.zeros_like(data[self.out_field])
        for field in self.input_fields:
            total += data[field]
        data[self.out_field] = total

        return data
