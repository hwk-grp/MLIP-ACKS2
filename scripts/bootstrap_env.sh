#!/usr/bin/env bash

set -Eeuo pipefail

die() {
    printf '[ERROR] %s\n' "$*" >&2
    exit 2
}

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROFILE="${1:-${ACKS2_DEVICE:-cuda}}"
ENV_NAME="${ACKS2_ENV_NAME:-nequip-acks2}"

case "$PROFILE" in
    cuda | cu126)
        PROFILE="cuda"
        REQUIREMENTS_FILE="${ROOT_DIR}/requirements-cu126.txt"
        ;;
    cpu)
        REQUIREMENTS_FILE="${ROOT_DIR}/requirements-cpu.txt"
        ;;
    *)
        die "Usage: $0 [cuda|cpu] (received: ${PROFILE})"
        ;;
esac

case "$ENV_NAME" in
    "" | *[!A-Za-z0-9_.-]*)
        die "ACKS2_ENV_NAME must be a Conda environment name, not a path: ${ENV_NAME}"
        ;;
esac

if [[ -n "${CONDA_EXE:-}" ]]; then
    if [[ -x "$CONDA_EXE" ]]; then
        CONDA_BIN="$CONDA_EXE"
    else
        CONDA_BIN="$(command -v -- "$CONDA_EXE" 2>/dev/null || true)"
    fi
else
    CONDA_BIN="$(command -v conda 2>/dev/null || true)"
fi

[[ -n "$CONDA_BIN" && -x "$CONDA_BIN" ]] || die \
    "Conda was not found. Install Miniconda/Anaconda or set CONDA_EXE to the Conda executable."
[[ -f "${ROOT_DIR}/environment.yml" ]] || die "Missing ${ROOT_DIR}/environment.yml"
[[ -f "$REQUIREMENTS_FILE" ]] || die "Missing ${REQUIREMENTS_FILE}"

cd -- "$ROOT_DIR"

if "$CONDA_BIN" env list | awk -v target="$ENV_NAME" '
    $1 == target { found = 1 }
    END { exit(found ? 0 : 1) }
'; then
    printf '[INFO] Updating Conda environment %s\n' "$ENV_NAME"
    "$CONDA_BIN" env update --name "$ENV_NAME" --file environment.yml
else
    printf '[INFO] Creating Conda environment %s\n' "$ENV_NAME"
    "$CONDA_BIN" env create --name "$ENV_NAME" --file environment.yml
fi

printf '[INFO] Installing the %s dependency profile\n' "$PROFILE"
"$CONDA_BIN" run --name "$ENV_NAME" \
    python -m pip install --requirement "$REQUIREMENTS_FILE"
"$CONDA_BIN" run --name "$ENV_NAME" \
    python -m pip install --no-deps --editable "$ROOT_DIR"

"$CONDA_BIN" run --name "$ENV_NAME" python -c \
    'import ase, e3nn, numpy, scipy, torch, torch_scatter, yaml; print(f"torch={torch.__version__} cuda_build={torch.version.cuda} cuda_available={torch.cuda.is_available()}"); print(f"numpy={numpy.__version__} scipy={scipy.__version__} ase={ase.__version__} e3nn={e3nn.__version__} pyyaml={yaml.__version__} torch_scatter={torch_scatter.__version__}")'

printf '\n[OK] Environment %s is ready.\n' "$ENV_NAME"
printf 'Activate it with: conda activate %s\n' "$ENV_NAME"
if [[ "$PROFILE" == "cuda" ]]; then
    printf 'CUDA availability is checked again when an evaluation job starts.\n'
fi
