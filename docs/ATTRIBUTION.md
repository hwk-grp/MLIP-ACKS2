# Attribution

## NequIP

This package is based on NequIP 0.6.1 (MIT).

Upstream: https://github.com/mir-group/nequip

Cite:

> Batzner et al., Nature Communications 13, 2453 (2022).
> https://doi.org/10.1038/s41467-022-29939-5

## PyTorch Geometric (vendored subset)

`nequip/utils/torch_geometric/` comes from PyG 2.0.1 (MIT).

Upstream: https://github.com/pyg-team/pytorch_geometric/tree/2.0.1

The PyG 2.0.1 MIT notice is distributed with the package at
`nequip/utils/torch_geometric/LICENSE`.

## ACKS2

> Verstraelen et al., J. Chem. Phys. 138, 074108 (2013).
> https://doi.org/10.1063/1.4791569

## Datasets

Carbon-chain and Ag3 are prepared from the official Materials Cloud record:

> Ko et al., "A fourth-generation high-dimensional neural network potential
> with accurate electrostatics including non-local charge transfer."
> https://doi.org/10.24435/materialscloud:f3-yh

Cu-BTA is downloaded from the [nequip-charge source
repository](https://github.com/ahmad-research-group/nequip-charge/blob/60eb4d71221b7d2ac0c3dc5e58559dc3ac6470c0/datasets/Cu-BTA/Cu-BTA.extxyz).
Source publication:

> Maruf, Kim, and Ahmad, "Learning Long-Range Interactions in Equivariant
> Machine Learning Interatomic Potentials via Electronic Degrees of Freedom."
> https://doi.org/10.1021/acs.jpclett.5c02352

The Cu-BTA data file is not included. See `datasets/README.md` for preparation.
