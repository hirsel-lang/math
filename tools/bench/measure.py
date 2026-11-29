#!/usr/bin/env python3
"""Run paired perf stat measurements on a CPU reserved for timing."""

import argparse
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess


ROWS = (
    ("axpy", 4096, 10000),
    ("dot", 4096, 10000),
    ("gemv", 1024, 48),
    ("gemm", 64, 128),
    ("gemm", 256, 4),
    ("gemm", 512, 2),
    ("gemm", 1024, 1),
    ("lu", 256, 8),
    ("chol", 256, 8),
    ("qr", 256, 4),
    ("fft", 1024, 384),
    ("fft", 2048, 192),
    ("fft", 4096, 96),
    ("fft", 65536, 5),
    ("fft", 1000, 192),
    ("fft", 1009, 192),
    ("mat4_mul", 4, 1000000),
    ("mat4_inverse", 4, 1000000),
    ("transform_point", 4, 1000000),
    ("slerp", 4, 250000),
    ("moments", 1048576, 8),
    ("quantile", 65536, 48),
    ("normal", 1, 2000000),
    ("exponential", 1, 500000),
    ("poisson", 1, 300000),
    ("categorical", 4, 2000000),
)
COUNTERS = ("instructions:u", "cycles:u", "duration_time")
ROUNDING_TOLERANCE = {"fft", "slerp", "normal", "exponential"}


def same_checksum(operation, left, right):
    if left == right:
        return True
    if operation not in ROUNDING_TOLERANCE:
        return False
    a, b = (struct.unpack(">d", bits.to_bytes(8, "big"))[0] for bits in (left, right))
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-10)


def measure(executable, operation, size, repetitions):
    completed = subprocess.run(
        ["perf", "stat", "--no-big-num", "-x", ";", "-e", ",".join(COUNTERS), "--",
         str(executable), operation, str(size), str(repetitions)],
        capture_output=True, text=True, check=True,
    )
    counters = {}
    for line in completed.stderr.splitlines():
        columns = line.split(";")
        if len(columns) > 4 and columns[2] in COUNTERS:
            if float(columns[4]) != 100.0:
                raise ValueError(f"multiplexed measurement: {line}")
            counters[columns[2]] = int(columns[0])
    if set(counters) != set(COUNTERS) or min(counters.values()) <= 0:
        raise ValueError(f"incomplete perf result: {completed.stderr}")
    return int(completed.stdout.strip()), counters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--only", nargs="+", help="operation names to measure")
    args = parser.parse_args()
    binaries = {
        "Hirsel": args.binaries.resolve() / "hirsel-math",
        "Rust": args.binaries.resolve() / "rust-math",
    }
    print("| Operation | n | Repetitions | H/R instructions | H/R cycles | H/R wall |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |", flush=True)
    with args.raw.open("w") as stream:
        for operation, size, repetitions in ROWS:
            if args.only and operation not in args.only:
                continue
            ratios = {name: [] for name in COUNTERS}
            for pair in range(60):
                order = ("Hirsel", "Rust") if pair % 2 == 0 else ("Rust", "Hirsel")
                samples = {
                    name: measure(binaries[name], operation, size, repetitions)
                    for name in order
                }
                hirsel, rust = samples["Hirsel"], samples["Rust"]
                if not same_checksum(operation, hirsel[0], rust[0]):
                    raise ValueError(f"checksum mismatch {operation} {size}: {hirsel[0]} != {rust[0]}")
                for counter in COUNTERS:
                    ratios[counter].append(hirsel[1][counter] / rust[1][counter])
                stream.write(json.dumps(dict(operation=operation, size=size, repetitions=repetitions,
                                             pair=pair, samples=samples)) + "\n")
                stream.flush()
            metrics = " | ".join(f"{statistics.median(ratios[name]):.3f}" for name in COUNTERS)
            print(f"| {operation} | {size} | {repetitions} | {metrics} |", flush=True)


if __name__ == "__main__":
    main()
