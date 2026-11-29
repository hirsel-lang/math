#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
output=$(realpath -m -- "${1:?usage: build.sh output-directory}")
mkdir -p "$output"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

source "$root/tools/stage-consumer.sh"
stage_consumer "$root" tools/bench "$scratch"
hirsel build "$scratch" --locked --release --set build.root_limit=268435456 --grant Stdout -o "$output/hirsel-math"
python3 "$root/tools/bench/ziggurat_tables.py" "$root/dist/normal_tables.hirsel" > "$scratch/ziggurat.rs"
MATH_ZIG_TABLES="$scratch/ziggurat.rs" rustc --edition 2024 -C opt-level=3 -C target-cpu=x86-64-v2 -C codegen-units=1 -C overflow-checks=yes \
    "$root/tools/bench/twin.rs" -o "$output/rust-math"
