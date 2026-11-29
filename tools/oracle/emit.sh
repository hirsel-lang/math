#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
output=$(realpath -m -- "${1:?usage: emit.sh output-directory}")
mkdir -p "$output"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

source "$root/tools/stage-consumer.sh"
stage_consumer "$root" tools/oracle "$scratch"
hirsel run "$scratch" --locked --release --set build.root_limit=268435456 --grant Stdout > "$output/math.txt"
