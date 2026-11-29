#!/usr/bin/env python3
"""Compare the packed-library fixtures to independent numerical implementations."""

from pathlib import Path
import struct
import sys

import mpmath as mp
import numpy as np
from scipy import special, stats


FFT_SIZES = {1, 2, 6, 17, 64, 127, 256, 1009}
SOLVE_SIZES = {1, 2, 5, 9, 24}
PROBABILITY_RTOL = 4e-13


def doubles(tokens):
    return np.array([struct.unpack(">d", bytes.fromhex(token))[0] for token in tokens])


def compare(kind, output, expected, *, rtol=PROBABILITY_RTOL, atol=0.0):
    np.testing.assert_allclose(output, expected, rtol=rtol, atol=atol, err_msg=kind)


def fft(n, x):
    half = n // 2 + 1
    assert x.size == 4 * n + 2 * half
    signal = x[:n] + 1j * x[n : 2 * n]
    actual = x[2 * n : 3 * n] + 1j * x[3 * n : 4 * n]
    real_actual = x[4 * n : 4 * n + half] + 1j * x[4 * n + half :]
    abs_tol = 64 * np.finfo(np.float64).eps * n
    compare(f"fft {n}", actual, np.fft.fft(signal), atol=abs_tol)
    compare(f"rfft {n}", real_actual, np.fft.rfft(signal.real), atol=abs_tol)


def solve(n, x):
    m = n + 3
    sizes = [n * n, n * 2, m * n, m * 2, n * 2, n * 2, n * 2]
    assert x.size == sum(sizes)
    a, b, fit_x, fit_y, lu, cholesky, qr = np.split(x, np.cumsum(sizes)[:-1])
    a = a.reshape(n, n)
    b = b.reshape(n, 2)
    spd = a.T @ a + np.eye(n)
    lower = np.linalg.cholesky(spd)
    fit_x = fit_x.reshape(m, n)
    fit_y = fit_y.reshape(m, 2)
    compare(f"LU solve {n}", lu.reshape(n, 2), np.linalg.solve(a, b), atol=8e-15)
    compare(f"Cholesky solve {n}", cholesky.reshape(n, 2),
            np.linalg.solve(lower.T, np.linalg.solve(lower, b)), atol=8e-15)
    compare(f"QR least squares {n}", qr.reshape(n, 2),
            np.linalg.lstsq(fit_x, fit_y, rcond=None)[0], atol=1.6e-14)


def statistics(n, values):
    assert values.size == 2 * n + 17
    x, y, actual = np.split(values, [n, 2 * n])
    fit = stats.linregress(x, y)
    residual = y - (fit.slope * x + fit.intercept)
    expected = [
        np.mean(x), np.var(x, ddof=1), np.var(x), np.std(x, ddof=1),
        stats.skew(x), stats.kurtosis(x), np.min(x), np.max(x),
        np.cov(x, y, ddof=1)[0, 1], stats.pearsonr(x, y).statistic,
        stats.spearmanr(x, y).statistic, fit.slope, fit.intercept, fit.rvalue ** 2,
        np.sqrt(np.sum(residual ** 2) / (n - 2)), np.quantile(x, 0.25), np.median(x),
    ]
    compare("descriptive statistics", actual, expected, atol=1.6e-14)


UNIFORM = stats.uniform(loc=-2.0, scale=7.0)
EXPONENTIAL = stats.expon(scale=1 / 0.7)
BINOMIAL = stats.binom(n=81, p=0.71)
POISSON = stats.poisson(mu=63.0)


def continuous(values):
    assert values.size == 10
    x, *actual = values
    with mp.workdps(75):
        z = mp.mpf(float(x))
        ln_pdf = -z ** 2 / 2 - mp.log(2 * mp.pi) / 2
        cdf = mp.erfc(-z / mp.sqrt(2)) / 2
        sf = mp.erfc(z / mp.sqrt(2)) / 2
        expected = [
            UNIFORM.pdf(x) if x < 5 else 0.0,
            UNIFORM.cdf(x),
            EXPONENTIAL.pdf(x),
            EXPONENTIAL.cdf(x),
            EXPONENTIAL.sf(x),
            float(mp.exp(ln_pdf)), float(ln_pdf), float(cdf), float(sf),
        ]
    compare(f"continuous x={x}", actual, expected, atol=1e-16)


def quantile(values):
    assert values.size == 4
    p, *actual = values
    # AS241 works well into the tail, where erfinv needs >300 decimal digits
    # to preserve the argument 2*p-1.
    with mp.workdps(350):
        z = mp.sqrt(2) * mp.erfinv(2 * mp.mpf(float(p)) - 1)
    scipy_z = special.ndtri(p)
    compare(f"oracle normal quantile p={p}", scipy_z, float(z), rtol=2e-15, atol=2e-15)
    compare(f"uniform quantile p={p}", actual[0], UNIFORM.ppf(p), atol=1e-15)
    compare(f"exponential quantile p={p}", actual[1], EXPONENTIAL.ppf(p))
    compare(f"normal quantile p={p}", actual[2], float(z), rtol=4e-15, atol=2e-15)


def discrete(k, actual):
    assert actual.size == 8
    categorical = (0.0, 1 / 11, 3 / 11, 7 / 11)
    expected = [
        stats.bernoulli.pmf(k, 0.27), categorical[k] if k < len(categorical) else 0.0,
        BINOMIAL.pmf(k), BINOMIAL.logpmf(k), BINOMIAL.cdf(k),
        POISSON.pmf(k), POISSON.logpmf(k), POISSON.cdf(k),
    ]
    compare(f"discrete k={k}", actual, expected, rtol=6e-13)


def main(directory):
    fft_sizes = set()
    solve_sizes = set()
    stats_sizes = set()
    grid = {"continuous": set(), "quantile": set(), "discrete": set()}
    errors = []
    for row in (directory / "math.txt").read_text().splitlines():
        kind, *fields = row.split()
        try:
            match kind:
                case "fft" | "solve" | "stats" | "discrete":
                    size = int(fields[0])
                    values = doubles(fields[1:])
                    match kind:
                        case "fft":
                            assert size not in fft_sizes
                            fft_sizes.add(size)
                            fft(size, values)
                        case "solve":
                            assert size not in solve_sizes
                            solve_sizes.add(size)
                            solve(size, values)
                        case "stats":
                            assert size not in stats_sizes
                            stats_sizes.add(size)
                            statistics(size, values)
                        case "discrete":
                            assert size not in grid[kind]
                            grid[kind].add(size)
                            discrete(size, values)
                case "continuous" | "quantile":
                    values = doubles(fields)
                    coordinate = values[0]
                    assert coordinate not in grid[kind]
                    grid[kind].add(coordinate)
                    (continuous if kind == "continuous" else quantile)(values)
                case _:
                    raise ValueError(f"unknown oracle row {kind!r}")
        except AssertionError as error:
            errors.append(f"{kind} {fields[0]} {error}")
    assert fft_sizes == FFT_SIZES and solve_sizes == SOLVE_SIZES and stats_sizes == {103}
    assert grid["continuous"] == {i / 4 for i in range(-40, 41)}
    assert grid["quantile"] == {
        0.0, 1e-300, 1e-150, 1e-25, 0.025, 0.071, 0.075, 0.18, 0.5, 0.82,
        0.925, 0.975, 0.9999999999999999, 1.0,
    }
    assert grid["discrete"] == set(range(111))
    if errors:
        for error in errors[:10]:
            print(error, file=sys.stderr)
        raise SystemExit(f"{len(errors)} oracle rows failed")
    print("Verified 8 FFT sizes, 5 solve sizes, descriptive statistics and 206 distribution rows.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
