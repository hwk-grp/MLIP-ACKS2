# Datasets

Dataset files are prepared locally and are not tracked by Git. Download and
prepare them with:

```bash
python scripts/prepare_datasets.py
```

## Carbon-chain and Ag3

Official source: [Materials Cloud record
f3-yh](https://doi.org/10.24435/materialscloud:f3-yh).

To use an archive downloaded separately:

```bash
python scripts/prepare_datasets.py --archive /path/to/datasets.tar.gz
```

## Cu-BTA

Source: [Cu-BTA.extxyz in
nequip-charge](https://github.com/ahmad-research-group/nequip-charge/blob/60eb4d71221b7d2ac0c3dc5e58559dc3ac6470c0/datasets/Cu-BTA/Cu-BTA.extxyz).
The data are described in the [source
publication](https://doi.org/10.1021/acs.jpclett.5c02352).

To use a copy downloaded separately:

```bash
python scripts/prepare_datasets.py --cu-bta-source /path/to/Cu-BTA.extxyz
```

`--cu-bta-source` also accepts an HTTPS URL.
