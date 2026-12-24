#!/usr/bin/env bash
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == run ]] && ! command -v plumed >/dev/null; then
    env_file=${PLUMED_ENV:-/share/scripts/gromacs-2020.6_env.sh}
    [[ -r $env_file ]] || { echo "Set PLUMED_ENV or load PLUMED first" >&2; exit 2; }
    source "$env_file"
fi
set -u
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg
exec "${PYTHON:-python3}" "$here/lipid.py" "$@"
