"""Benford's Law helpers: leading digits, expected shares, chi-square test.

Benford's Law describes the *distribution* of leading digits across many numbers.
It says nothing about a single number, so the tests here only make sense on a
collection of values (a file, a cluster, a batch).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

D1 = np.arange(1, 10)
D2 = np.arange(10, 100)
P1 = np.log10(1 + 1 / D1)          # expected share of each first digit
P2 = np.log10(1 + 1 / D2)          # expected share of each first-two-digit pair

# Minimum sample sizes below which we refuse to give a verdict
MIN_N = {1: 100, 2: 1000}
# Nigrini's mean-absolute-deviation conformity cut-offs: close / acceptable / marginal
MAD_CUTS = {1: (0.006, 0.012, 0.015), 2: (0.0012, 0.0018, 0.0022)}
ALPHA = 0.05


def leading_digits(x, k: int = 1) -> np.ndarray:
    """First k significant digits as integers (0 for non-positive / non-finite input)."""
    x = np.asarray(x, dtype=float)
    out = np.zeros(x.shape, dtype=np.int64)
    ok = np.isfinite(x) & (x > 0)
    if not ok.any():
        return out
    xv = x[ok]
    e = np.floor(np.log10(xv))
    lo, hi = 10 ** (k - 1), 10 ** k
    lead = np.floor(np.round(xv / 10.0 ** (e - k + 1), 9)).astype(np.int64)
    # repair float error at exact powers of ten
    lead = np.where(lead < lo, np.floor(np.round(xv / 10.0 ** (e - k), 9)), lead).astype(np.int64)
    lead = np.where(lead >= hi, np.floor(np.round(xv / 10.0 ** (e - k + 2), 9)), lead).astype(np.int64)
    out[ok] = lead
    return out


def expected_share(digits: np.ndarray, k: int) -> np.ndarray:
    """Benford expected share for each leading-digit value (k = 1 or 2)."""
    digits = np.asarray(digits)
    p = np.zeros(digits.shape, dtype=float)
    ok = digits > 0
    p[ok] = np.log10(1 + 1 / digits[ok])
    return p


def rarity(digits: np.ndarray, k: int) -> np.ndarray:
    """Benford surprisal, -log10(expected share); larger = rarer under Benford's Law."""
    p = expected_share(digits, k)
    return -np.log10(np.where(p > 0, p, 1.0))


def mad_class(mad: float, k: int) -> str:
    close, acceptable, marginal = MAD_CUTS[k]
    if mad <= close:
        return "close conformity"
    if mad <= acceptable:
        return "acceptable conformity"
    if mad <= marginal:
        return "marginally acceptable"
    return "non-conformity"


def benford_test(values, k: int = 1, min_n: int | None = None) -> dict:
    """Chi-square goodness-of-fit against Benford's Law for the first k digits."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    n = int(len(v))
    digits, p = (D1, P1) if k == 1 else (D2, P2)
    min_n = MIN_N[k] if min_n is None else min_n
    lead = leading_digits(v, k)
    obs = np.bincount(lead - digits[0], minlength=len(digits))[: len(digits)] if n else np.zeros(len(digits), int)
    exp = p * n
    res = {"k": k, "n": n, "digits": digits, "observed": obs, "expected": exp,
           "obs_share": obs / n if n else np.zeros(len(digits)), "exp_share": p,
           "min_n": min_n, "reliable": n >= min_n, "df": len(digits) - 1}
    if n == 0:
        res.update(chi2=np.nan, p_value=np.nan, mad=np.nan, mad_class="n/a",
                   verdict="No data", message="No positive values to test.")
        return res
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    pval = float(stats.chi2.sf(chi2, res["df"]))
    mad = float(np.mean(np.abs(obs / n - p)))
    res.update(chi2=chi2, p_value=pval, mad=mad, mad_class=mad_class(mad, k))
    label = "first-digit" if k == 1 else "first-two-digit"
    if not res["reliable"]:
        res["verdict"] = "Too few rows for a verdict"
        res["message"] = (f"Only {n:,} rows: the {label} test needs roughly {min_n:,} or more to be "
                          f"reliable, so no conforms / does-not-conform verdict is given.")
    else:
        res["verdict"] = "Does not conform" if pval < ALPHA else "Conforms"
        res["message"] = ""
    return res
