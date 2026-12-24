#!/usr/bin/env bash
# One job per explicit window. Argument after -- is forwarded to lipid.py run.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
windows=()
while (( $# )) && [[ $1 != -- ]]; do
    windows+=("$1")
    shift
done
if (( $# )); then shift; fi
(( ${#windows[@]} )) || { echo 'usage: bash submit.sh WINDOW... [-- OPTIONS...]' >&2; exit 2; }
failed=0
tag=lipid_fef
arguments=("$@")
for ((i=0; i<${#arguments[@]}; i++)); do
    case "${arguments[i]}" in
        --tag) tag=${arguments[i+1]:-} ;;
        --tag=*) tag=${arguments[i]#--tag=} ;;
        --recursive) echo "Use explicit window paths with submit.sh" >&2; exit 2 ;;
    esac
done
for window in "${windows[@]}"; do
    if ! dir=$(cd -- "$window" && pwd); then failed=1; continue; fi
    if [[ -e $dir/$tag ]]; then
        echo "Output exists: $dir/$tag. Choose a new --tag." >&2
        failed=1
        continue
    fi
    if ! bash "$here/run.sh" check "$dir" "$@"; then failed=1; continue; fi
    printf -v command '%q ' bash "$here/run.sh" run "$dir" "$@"
    sbatch --partition="${PARTITION:-cps6}" --ntasks=1 --cpus-per-task=1 \
        --job-name="fef-$(basename -- "$dir")" --chdir="$dir" \
        --output="$dir/lipid-fef-%j.log" --wrap="$command" || failed=1


done
exit "$failed"
