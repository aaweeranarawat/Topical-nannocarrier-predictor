"""Variance decomposition of ln RER with a random intercept per paper (REML, implemented directly: no statsmodels).
    y = X b + u_paper + e,  u ~ N(0, s_u^2),  e ~ N(0, s_e^2)       ICC = s_u^2 / (s_u^2 + s_e^2)
Models: (A) intercept only; (B) + fixed effects for comparator type, skin model, carrier class, reporting unit.
Also reports the molecule-level ICC (random intercept per InChIKey).  Paper-cluster bootstrap CIs.
    python mixed_effects.py -> results/mixed_effects.txt
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import json
from contextlib import suppress

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

d = pd.read_csv("dataset.csv").reset_index(drop=True)
y = d.ln_rer.values


def design(df, cols):
    """Fixed-effects design matrix: intercept plus dummy-coded columns (first level dropped); intercept only if no columns."""
    if not cols:
        return np.ones((len(df), 1))
    X = pd.get_dummies(df[cols], drop_first=True, dtype=float)
    return np.column_stack([np.ones(len(df)), X.values])


def reml(y, X, g):
    """returns dict(s_u2, s_e2, icc, beta)"""
    codes, inv = np.unique(g, return_inverse=True)
    k = len(codes)
    ni = np.bincount(inv).astype(float)
    N, p = X.shape
    S1 = np.zeros((k, p))
    np.add.at(S1, inv, X)  # X_i' 1
    y1 = np.bincount(inv, weights=y)  # 1' y_i
    XtX = X.T @ X
    Xty = X.T @ y
    yty = y @ y

    def parts(lam):
        """GLS pieces at variance ratio lam: information matrix A, coefficients beta and the residual sum of squares."""
        w = lam / (1 + lam * ni)
        A = XtX - (S1.T * w) @ S1
        b = Xty - (S1.T * w) @ y1
        beta = np.linalg.solve(A + 1e-9 * np.eye(p), b)
        rss = yty - (w * y1**2).sum() - b @ beta
        return A, beta, rss

    def nll(loglam):
        """Negative REML log-likelihood (profiled over the residual variance) as a function of log(variance ratio)."""
        lam = np.exp(loglam)
        A, beta, rss = parts(lam)
        s2 = max(rss, 1e-12) / (N - p)
        return 0.5 * (
            (N - p) * np.log(s2) + np.log1p(lam * ni).sum() + np.linalg.slogdet(A + 1e-9 * np.eye(p))[1]
        )

    r = minimize_scalar(nll, bounds=(-12, 8), method="bounded")
    lam = np.exp(r.x)
    A, beta, rss = parts(lam)
    s_e2 = rss / (N - p)
    s_u2 = lam * s_e2
    return dict(s_u2=s_u2, s_e2=s_e2, icc=s_u2 / (s_u2 + s_e2), beta=beta)


def boot_icc(cols, group, B=300, seed=0):
    """resample the clustering unit itself (papers for the paper ICC, molecules for the molecule ICC); copies stay distinct clusters"""
    rng = np.random.default_rng(seed)
    key = d.pmcid if group == "pmcid" else d.inchikey
    units = key.unique()
    by = {u: d.index[key == u].values for u in units}
    out = []
    for _ in range(B):
        pick = rng.choice(units, len(units))
        idx = np.concatenate([by[u] for u in pick])
        gid = np.concatenate([[j] * len(by[u]) for j, u in enumerate(pick)])
        sub = d.iloc[idx].reset_index(drop=True)
        with suppress(Exception):
            out.append(reml(sub.ln_rer.values, design(sub, cols), gid)["icc"])
    return np.percentile(out, [2.5, 97.5])


L = []


def say(s=""):
    """Print a report line and keep it for results/mixed_effects.txt."""
    L.append(s)
    print(s)


FIX = ["comparator_type", "skin_model", "carrier_class", "retention_unit"]
say(
    f"VARIANCE DECOMPOSITION OF ln RER  (n={len(d)} rows, {d.pmcid.nunique()} papers, {d.inchikey.nunique()} molecules; total variance {y.var(ddof=1):.2f}, sd {y.std(ddof=1):.2f})"
)

A = reml(y, design(d, []), d.pmcid.values)
ciA = boot_icc([], "pmcid")
say("\n(A) random paper intercept, no covariates")
say(
    f"    between-paper variance {A['s_u2']:.2f}, within-paper {A['s_e2']:.2f}  ->  ICC {A['icc']:.2f}  (paper-cluster 95% CI [{ciA[0]:.2f}, {ciA[1]:.2f}])"
)
say(
    f"    i.e. about {A['icc']:.0%} of the variation in ln RER is between papers; within-paper sd is {np.sqrt(A['s_e2']):.2f} vs total sd {y.std(ddof=1):.2f}"
)

X = design(d, FIX)
B = reml(y, X, d.pmcid.values)
ciB = boot_icc(FIX, "pmcid")
fe_var = np.var(X @ B["beta"])
say("\n(B) + fixed effects (comparator, skin model, carrier class, unit)")
say(
    f"    between-paper variance {B['s_u2']:.2f}, within-paper {B['s_e2']:.2f}  ->  residual ICC {B['icc']:.2f}  (95% CI [{ciB[0]:.2f}, {ciB[1]:.2f}])"
)
say(
    f"    fixed effects explain {fe_var / (fe_var + B['s_u2'] + B['s_e2']):.0%} of total variance in-sample (marginal R2, optimistic: {X.shape[1] - 1} parameters on {len(d)} rows)"
)

M = reml(y, design(d, []), d.inchikey.values)
ciM = boot_icc([], "inchikey")
say("\n(C) random MOLECULE intercept, no covariates (the unit the CV holds out)")
mp = d.groupby("inchikey").pmcid.nunique()
say(
    f"    ICC {M['icc']:.2f} (95% CI [{ciM[0]:.2f}, {ciM[1]:.2f}]); {int((mp > 1).sum())} of {len(mp)} molecules appear in more than one paper, so molecule and paper effects are largely confounded"
)
say("\nWHAT IT MEANS")
say(
    "  - A large between-paper share means the outcome depends heavily on each study's setup (skin source, assay, vehicle, units, time),"
)
say(
    "    which a molecule/carrier model cannot see. This is a plausible reason compound-held-out CV does not beat the mean; it is not proof."
)
say(
    "  - Caveats: REML on 314 rows, normal random effects (residuals are heavy-tailed), one random intercept (no paper x carrier effects),"
)
say(
    "    bootstrap CIs resample whole papers. Single-row papers contribute to within-paper variance only through the fixed-effect fit."
)
json.dump(
    dict(
        icc=A["icc"],
        icc_lo=ciA[0],
        icc_hi=ciA[1],
        icc_adj=B["icc"],
        adj_lo=ciB[0],
        adj_hi=ciB[1],
        icc_mol=M["icc"],
        mol_lo=ciM[0],
        mol_hi=ciM[1],
        within_sd=float(np.sqrt(A["s_e2"])),
        total_sd=float(y.std(ddof=1)),
        fixed_r2=float(fe_var / (fe_var + B["s_u2"] + B["s_e2"])),
    ),
    open("results/mixed_effects.json", "w"),
    indent=1,
)
open("results/mixed_effects.txt", "w").write("\n".join(L))
