#!/usr/bin/env bash

stage_consumer() {
    local root=$1 fixture=$2 scratch=$3 packed digest
    packed=$(hirsel pack "$root" --output "$scratch/math.hpkg")
    read -r _ _ digest <<< "$packed"
    if [[ ! $digest =~ ^sha256:[0-9a-f]{64}$ ]]; then
        printf '%s\n' "$packed" >&2
        return 1
    fi
    sed "s/@MATH_ROOT@/$digest/" "$root/$fixture/hirsel.hdata.in" > "$scratch/hirsel.hdata"
    cp "$root/$fixture/"*.hirsel "$scratch/"
    hirsel lock "$scratch" >&2
}
