#!/usr/bin/env bash
# Prépare les quatre sous-ensembles à l'aide de l'image du dashboard.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
docker compose version >/dev/null
docker info >/dev/null

# Compose résout .env et les priorités du shell comme au démarrage.
data_dir="$(docker compose config --environment | sed -n 's/^PREDICTAI_DATA_DIR=//p')"
data_dir="${data_dir:-data/raw}"
mkdir -p -- "$data_dir"
data_dir="$(cd -- "$data_dir" && pwd -P)"

mounts=(--mount "type=bind,source=$data_dir,target=/app/data/raw")
case "${1:-}" in
    --archive)
        if [[ $# != 2 || ! -f "$2" ]]; then
            printf '%s\n' "Usage : bash scripts/prepare_data.sh [--archive chemin.zip | --verify-only]" >&2
            exit 2
        fi
        archive="$(realpath -- "$2")"
        mounts+=(--mount "type=bind,source=$archive,target=/input/archive.zip,readonly")
        set -- --archive /input/archive.zip
        ;;
    --verify-only) [[ $# == 1 ]] || exit 2 ;;
    "") [[ $# == 0 ]] || exit 2 ;;
    *) printf '%s\n' "Option inconnue : $1" >&2; exit 2 ;;
esac
if ! docker image inspect predictai-dashboard:local >/dev/null 2>&1; then
    docker compose build dashboard
fi
docker run --rm --user "$(id -u):$(id -g)" "${mounts[@]}" \
    predictai-dashboard:local python scripts/download_data.py "$@"
