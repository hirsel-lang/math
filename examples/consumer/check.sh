#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

source "$root/tools/stage-consumer.sh"
stage_consumer "$root" examples/consumer "$scratch"
hirsel check "$scratch" --locked
hirsel run "$scratch" --locked --set build.root_limit=67108864
hirsel audit "$scratch" --json | jq -e '.result.packages[] | select(.id == "hirsel.ai/math@1") | .card.verdict == "pure"'
