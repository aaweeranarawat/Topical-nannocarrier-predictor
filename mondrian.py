"""Group-conditional (Mondrian) split-conformal CQR vs the global CQR in model.py.
Same model (formulation-only LightGBM quantiles, alpha 0.1/0.9), same compound-grouped 5-fold CV and the
same fit/calibration split of the TRAINING fold (by molecule). The only change: the conformal correction Q
is computed within a group (carrier class / comparator type / skin model); groups with fewer than MIN_CAL
calibration rows fall back to the global Q. Repeated over REPS random calibration splits.
    python mondrian.py  ->  results/mondrian.{txt,csv}
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
import model as M

REPS, MIN_CAL, TARGET = 10, 10, M.TARGET_COV
VARS = ["carrier_class", "comparator_type", "skin_model"]


def qhat(E, target=TARGET):
    """Split-conformal correction: the ceil((n+1)*target)-th smallest nonconformity score."""
    k = int(np.ceil((len(E) + 1) * target)) - 1
    return np.sort(E)[min(k, len(E) - 1)]


def fold_scores(feats, y, groups, tr, rng, rungs):
    """fit quantile models on 2/3 of training molecules; return (models, cal_idx, cal scores)."""
    g_tr = groups[tr]
    uq = np.unique(g_tr)
    rng.shuffle(uq)
    cal_g = set(uq[: max(len(uq) // 3, 1)])
    is_cal = np.array([g in cal_g for g in g_tr])
    fit_i, cal_i = tr[~is_cal], tr[is_cal]
    Xf, Xc = feats.build(fit_i, cal_i, rungs)
    q = {
        a: lgb.LGBMRegressor(objective="quantile", alpha=a, **M.PARAMS).fit(Xf, y[fit_i])
        for a in (M.ALPHA_LO, M.ALPHA_HI)
    }
    return q, fit_i, cal_i


def band(q, X):
    """Sorted (lower, upper) quantile predictions for X."""
    B = np.sort(np.column_stack([q[M.ALPHA_LO].predict(X), q[M.ALPHA_HI].predict(X)]), axis=1)
    return B[:, 0], B[:, 1]


def group_q(E, labels, qglobal, min_cal=MIN_CAL):
    """Per-group conformal corrections; a group with fewer than min_cal calibration rows falls back to the global correction."""
    out = {}
    for g in np.unique(labels):
        e = E[labels == g]
        out[g] = qhat(e) if len(e) >= min_cal else qglobal
    return out


def main():
    """Compare global vs group-conditional CQR coverage over repeated calibration splits; writes results/mondrian.{txt,csv}."""
    df = pd.read_csv("dataset.csv").reset_index(drop=True)
    y, groups, n = df.ln_rer.values, df.inchikey.values, len(df)
    feats = M.Feats(df, None)
    gsplits = list(GroupKFold(n_splits=5).split(df, y, groups))
    rungs = {"form"}
    res = {k: [] for k in ["global"] + VARS}  # per rep: (lo, hi) arrays
    for rep in range(REPS):
        rng = np.random.default_rng(1000 + rep)
        lo = {k: np.full(n, np.nan) for k in res}
        hi = {k: np.full(n, np.nan) for k in res}
        for tr, te in gsplits:
            q, fit_i, cal_i = fold_scores(feats, y, groups, tr, rng, rungs)
            Xf, Xc = feats.build(fit_i, cal_i, rungs)
            _, Xt = feats.build(fit_i, te, rungs)
            clo, chi = band(q, Xc)
            E = np.maximum(clo - y[cal_i], y[cal_i] - chi)
            Qg = qhat(E)
            tlo, thi = band(q, Xt)
            lo["global"][te], hi["global"][te] = tlo - Qg, thi + Qg
            for v in VARS:
                Qm = group_q(E, df[v].values[cal_i], Qg)
                qt = np.array([Qm.get(g, Qg) for g in df[v].values[te]])
                lo[v][te], hi[v][te] = tlo - qt, thi + qt
        for k in res:
            res[k].append((lo[k], hi[k]))
    cover = {
        k: np.mean([(y >= lo_) & (y <= hi_) for lo_, hi_ in res[k]], axis=0) for k in res
    }  # per-row coverage prob over reps
    width = {k: np.mean([hi_ - lo_ for lo_, hi_ in res[k]], axis=0) for k in res}

    L, rows = [], []

    def say(s=""):
        """Print a report line and keep it for results/mondrian.txt."""
        L.append(s)
        print(s)

    say(
        f"MONDRIAN CONFORMAL  (formulation-only LGBM quantiles; compound-held-out 5-fold; {REPS} calibration-split repeats; target {TARGET:.0%}; n={n})"
    )
    say(
        f"  overall coverage  global {cover['global'].mean():.1%} | "
        + " | ".join(f"{v} {cover[v].mean():.1%}" for v in VARS)
    )
    say(
        f"  mean width        global {width['global'].mean():.2f} | "
        + " | ".join(f"{v} {width[v].mean():.2f}" for v in VARS)
    )
    for v in VARS:
        say(
            f"\n  by {v}  (groups with n>=15 used for the gap summary; <{MIN_CAL} calibration rows -> global fallback)"
        )
        say(
            f"    {'group':22s} {'n':>4s} {'papers':>6s} {'global cov':>11s} {'Mondrian cov':>13s} {'glob w':>7s} {'mond w':>7s}"
        )
        gaps_g, gaps_m = [], []
        for g, idx in df.groupby(v).indices.items():
            cg, cm = cover["global"][idx].mean(), cover[v][idx].mean()
            np_ = df.pmcid.values[idx]
            np_ = len(set(np_))
            rows.append(
                dict(
                    by=v,
                    group=g,
                    n=len(idx),
                    papers=np_,
                    cov_global=cg,
                    cov_mondrian=cm,
                    width_global=width["global"][idx].mean(),
                    width_mondrian=width[v][idx].mean(),
                )
            )
            if len(idx) >= 15:
                gaps_g.append(abs(cg - TARGET))
                gaps_m.append(abs(cm - TARGET))
            say(
                f"    {g:22s} {len(idx):4d} {np_:6d} {cg:11.1%} {cm:13.1%} {width['global'][idx].mean():7.2f} {width[v][idx].mean():7.2f}"
            )
        say(
            f"    mean |coverage - {TARGET:.0%}| over groups with n>=15:  global {np.mean(gaps_g):.3f}  Mondrian {np.mean(gaps_m):.3f}  (n groups {len(gaps_g)})"
        )
    say(
        "\n  Reading it: coverage per group is noisy when a group has few rows or papers (rows within a paper are correlated);"
    )
    say(
        "  differences of a few points in small groups are not evidence. The test is whether Mondrian narrows the gap in the BIG groups."
    )
    pd.DataFrame(rows).to_csv("results/mondrian.csv", index=False)
    open("results/mondrian.txt", "w").write("\n".join(L))


if __name__ == "__main__":
    main()
