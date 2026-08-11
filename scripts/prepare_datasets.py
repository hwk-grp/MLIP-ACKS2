#!/usr/bin/env python3
"""Prepare datasets used by the training configurations."""

from __future__ import annotations

import argparse
import shutil
import tarfile
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


MATERIALS_CLOUD_DOI = "https://doi.org/10.24435/materialscloud:f3-yh"
MATERIALS_CLOUD_ARCHIVE_URL = (
    "https://archive.materialscloud.org/records/bk6kw-4b895/files/"
    "datasets.tar.gz?download=1"
)
CU_BTA_EXTXYZ_URL = (
    "https://raw.githubusercontent.com/ahmad-research-group/nequip-charge/"
    "60eb4d71221b7d2ac0c3dc5e58559dc3ac6470c0/"
    "datasets/Cu-BTA/Cu-BTA.extxyz"
)

# Constants used to create the dataset variants expected by the configurations.
# Carbon-chain was converted with ASE 3.27 CODATA constants after the RuNNer
# coordinates and forces had been written to eight decimal places.
CARBON_BOHR_TO_ANGSTROM = 0.5291772105638411
CARBON_HARTREE_TO_EV = 27.211386024367243
CARBON_FORCE_TO_EV_PER_ANGSTROM = 51.422067090480645

# The pre-existing Ag3 benchmark file used these legacy conversion constants.
AG3_BOHR_TO_ANGSTROM = 0.52917721067
AG3_HARTREE_TO_EV = 27.211386245988
AG3_FORCE_TO_EV_PER_ANGSTROM = 51.42277249195

PROPERTIES = "Properties=species:S:1:pos:R:3:initial_charges:R:1:forces:R:3"
EXPECTED_COUNTS = {
    "carbon-chain": (10019, 125239),
    "ag3": (11013, 33039),
    "cu-bta": (400, 18400),
}


@dataclass(frozen=True)
class RunnerAtom:
    position: tuple[float, float, float]
    symbol: str
    charge_token: str
    force: tuple[float, float, float]


@dataclass(frozen=True)
class RunnerFrame:
    atoms: tuple[RunnerAtom, ...]
    energy: float
    charge_token: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Use a previously downloaded Materials Cloud datasets.tar.gz.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets",
        help="Dataset directory (default: repository datasets/).",
    )
    parser.add_argument(
        "--cu-bta-source",
        default=CU_BTA_EXTXYZ_URL,
        help="Cu-BTA extxyz URL or local file (default: source repository).",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "nequip-acks2-data/1"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)


def iter_runner_frames(lines: Iterable[str]) -> Iterable[RunnerFrame]:
    atoms: list[RunnerAtom] | None = None
    energy: float | None = None
    charge_token: str | None = None

    for line_number, raw_line in enumerate(lines, start=1):
        fields = raw_line.split()
        if not fields or fields[0].startswith("#"):
            continue
        keyword = fields[0]
        if keyword == "begin":
            if atoms is not None:
                raise ValueError(f"Nested begin at input line {line_number}")
            atoms, energy, charge_token = [], None, None
        elif keyword == "atom":
            if atoms is None or len(fields) != 10:
                raise ValueError(f"Invalid atom record at input line {line_number}")
            atoms.append(
                RunnerAtom(
                    position=tuple(float(value) for value in fields[1:4]),
                    symbol=fields[4],
                    charge_token=fields[5],
                    force=tuple(float(value) for value in fields[7:10]),
                )
            )
        elif keyword == "energy":
            if atoms is None or len(fields) != 2:
                raise ValueError(f"Invalid energy record at input line {line_number}")
            energy = float(fields[1])
        elif keyword == "charge":
            if atoms is None or len(fields) != 2:
                raise ValueError(f"Invalid charge record at input line {line_number}")
            charge_token = fields[1]
        elif keyword == "lattice":
            raise ValueError("The Carbon-chain and Ag3 source files must be nonperiodic")
        elif keyword == "end":
            if atoms is None or not atoms or energy is None or charge_token is None:
                raise ValueError(f"Incomplete frame ending at input line {line_number}")
            yield RunnerFrame(tuple(atoms), energy, charge_token)
            atoms, energy, charge_token = None, None, None
        else:
            raise ValueError(f"Unknown RuNNer keyword {keyword!r} at input line {line_number}")

    if atoms is not None:
        raise ValueError("RuNNer input ends inside a frame")


def member_lines(archive_path: Path, member_name: str) -> Iterable[str]:
    with tarfile.open(archive_path, mode="r:gz") as archive:
        try:
            member = archive.getmember(member_name)
        except KeyError as error:
            raise FileNotFoundError(f"Archive does not contain {member_name}") from error
        source = archive.extractfile(member)
        if source is None:
            raise FileNotFoundError(f"Archive member is not a file: {member_name}")
        for raw_line in source:
            yield raw_line.decode("utf-8")


def prepare_output(path: Path, overwrite: bool) -> Path:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (use --overwrite): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + ".tmp")


def write_carbon_chain(frames: Iterable[RunnerFrame], output: Path, overwrite: bool) -> None:
    temporary = prepare_output(output, overwrite)
    with temporary.open("w", encoding="utf-8") as destination:
        for frame in frames:
            energy = frame.energy * CARBON_HARTREE_TO_EV
            destination.write(f"{len(frame.atoms)}\n")
            destination.write(
                f'{PROPERTIES} energy={energy:.15g} free_energy={energy:.15g} '
                f'total_charge={frame.charge_token} pbc="F F F"\n'
            )
            for atom in frame.atoms:
                # Match the precision of the intermediate atomic-unit extxyz
                # from which the configured dataset was converted.
                position = [
                    float(f"{value:.8f}") * CARBON_BOHR_TO_ANGSTROM
                    for value in atom.position
                ]
                force = [
                    float(f"{value:.8f}") * CARBON_FORCE_TO_EV_PER_ANGSTROM
                    for value in atom.force
                ]
                values = " ".join(f"{value:.15g}" for value in position)
                force_values = " ".join(f"{value:.15g}" for value in force)
                destination.write(
                    f"{atom.symbol} {values} {atom.charge_token} {force_values}\n"
                )
    temporary.replace(output)


def write_ag3(frames: Iterable[RunnerFrame], output: Path, overwrite: bool) -> None:
    temporary = prepare_output(output, overwrite)
    with temporary.open("w", encoding="utf-8") as destination:
        for frame in frames:
            energy = frame.energy * AG3_HARTREE_TO_EV
            destination.write(f"{len(frame.atoms)}\n")
            destination.write(
                f'{PROPERTIES} energy={energy:.10f} total_charge={frame.charge_token} '
                f'free_energy={energy:.10f} pbc="F F F"\n'
            )
            for atom in frame.atoms:
                position = [value * AG3_BOHR_TO_ANGSTROM for value in atom.position]
                force = [value * AG3_FORCE_TO_EV_PER_ANGSTROM for value in atom.force]
                destination.write(
                    f"{atom.symbol} "
                    + "  ".join(
                        [
                            *(f"{value:.8f}" for value in position),
                            atom.charge_token,
                            *(f"{value:.8f}" for value in force),
                        ]
                    )
                    + "\n"
                )
    temporary.replace(output)


def validate_extxyz(path: Path, dataset: str) -> tuple[int, int]:
    frames = 0
    atoms = 0
    with path.open("r", encoding="utf-8") as source:
        while True:
            count_line = source.readline()
            if not count_line:
                break
            count = int(count_line.strip())
            header = source.readline()
            if PROPERTIES not in header or "energy=" not in header:
                raise ValueError(f"Invalid extxyz header in frame {frames}: {path}")
            for atom_index in range(count):
                if not source.readline():
                    raise ValueError(
                        f"Missing atom {atom_index} in frame {frames}: {path}"
                    )
            frames += 1
            atoms += count

    expected = EXPECTED_COUNTS[dataset]
    if (frames, atoms) != expected:
        raise ValueError(
            f"Unexpected {dataset} size: got {(frames, atoms)}, expected {expected}"
        )
    return frames, atoms


def copy_cu_bta(source_value: str, output: Path, overwrite: bool) -> None:
    temporary = prepare_output(output, overwrite)
    parsed = urllib.parse.urlparse(source_value)
    if parsed.scheme in {"http", "https"}:
        download(source_value, temporary)
    else:
        source = Path(source_value).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Cu-BTA source does not exist: {source}")
        shutil.copyfile(source, temporary)
    validate_extxyz(temporary, "cu-bta")
    temporary.replace(output)


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()

    temporary_archive: tempfile.NamedTemporaryFile | None = None
    if args.archive is None:
        temporary_archive = tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False)
        temporary_archive.close()
        archive_path = Path(temporary_archive.name)
        print(f"Downloading {MATERIALS_CLOUD_DOI}")
        download(MATERIALS_CLOUD_ARCHIVE_URL, archive_path)
    else:
        archive_path = args.archive.expanduser().resolve()
        if not archive_path.is_file():
            raise FileNotFoundError(f"Archive does not exist: {archive_path}")

    try:
        carbon_output = output_root / "Carbon-chain" / "Carbon-chain-angstrom-ev.extxyz"
        carbon_frames = iter_runner_frames(
            member_lines(archive_path, "datasets/Carbon_chain/input.data")
        )
        write_carbon_chain(carbon_frames, carbon_output, args.overwrite)
        print(f"Prepared {carbon_output}: {validate_extxyz(carbon_output, 'carbon-chain')}")

        ag3_output = output_root / "Ag3" / "Ag3.extxyz"
        ag3_frames = iter_runner_frames(
            member_lines(archive_path, "datasets/Ag_cluster/input.data")
        )
        write_ag3(ag3_frames, ag3_output, args.overwrite)
        print(f"Prepared {ag3_output}: {validate_extxyz(ag3_output, 'ag3')}")
    finally:
        if temporary_archive is not None:
            archive_path.unlink(missing_ok=True)

    cu_bta_output = output_root / "Cu-BTA" / "Cu-BTA.extxyz"
    copy_cu_bta(args.cu_bta_source, cu_bta_output, args.overwrite)
    print(f"Prepared {cu_bta_output}: {validate_extxyz(cu_bta_output, 'cu-bta')}")


if __name__ == "__main__":
    main()
