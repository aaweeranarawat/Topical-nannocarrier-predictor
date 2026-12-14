"""Ablation ladder, compound-held-out CV, raw vs conformal quantile coverage, marine subgroup.

    python3 model.py [--data dataset.csv] [--out results/] [--no-chemberta]

Everything data-dependent (median imputation, PCA, conformal correction) is fit INSIDE the
training fold. Groups are InChIKeys, never drug names.
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import argparse
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 0
PARAMS = dict(
    num_leaves=8,
    min_child_samples=10,
    learning_rate=0.05,
    n_estimators=600,
    colsample_bytree=0.6,
    subsample=0.8,
    subsample_freq=1,
    reg_lambda=1.0,
    verbose=-1,
    random_state=SEED,
)
DESCS = [
    ("MolLogP", Crippen.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("MolWt", Descriptors.MolWt),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("RingCount", Descriptors.RingCount),
    ("FractionCSP3", Descriptors.FractionCSP3),
    ("MolMR", Crippen.MolMR),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
]
NUMERIC = ["particle_size_nm", "zeta_potential_mv", "pdi", "encapsulation_efficiency_pct", "timepoint_h"]
CATEG = ["carrier_class", "skin_model", "comparator_type", "retention_unit"]
ALPHA_LO, ALPHA_HI, TARGET_COV = 0.1, 0.9, 0.80
N_PCA = 10


# ------------------------------------------------------------------ features
def rdkit_block(df):
    """RDKit descriptors (DESCS) for each row's SMILES; NaN where the SMILES is missing or unparseable."""
    rows = []
    for s in df.smiles_final:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        rows.append({n: (f(m) if m else np.nan) for n, f in DESCS})
    return pd.DataFrame(rows, index=df.index)


def formulation_block(df):
    """Block 3: straight from the extraction. NaNs kept; imputed per fold."""
    X = df[NUMERIC + [f"{c}__missing" for c in NUMERIC]].copy()
    X["log_particle_size"] = np.log(df.particle_size_nm)
    return pd.concat([X, pd.get_dummies(df[CATEG], dtype=float)], axis=1)


def chemberta_embeddings(df, cache):
    """Frozen ChemBERTa, masked mean pool, unique molecules only, keyed by InChIKey."""
    import torch

    torch.set_num_threads(1)  # multi-threaded torch + lightgbm OpenMP segfaults on macOS
    from transformers import AutoModel, AutoTokenizer

    uniq = df.drop_duplicates("inchikey")[["inchikey", "smiles_final"]]
    if cache.exists():
        z = np.load(cache, allow_pickle=True).item()
        if set(uniq.inchikey) <= set(z):
            return z
    name = "seyonec/ChemBERTa-zinc-base-v1"
    tok, mdl = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    out = {}
    with torch.no_grad():
        smi, keys = list(uniq.smiles_final), list(uniq.inchikey)
        for i in range(0, len(smi), 32):
            b = tok(smi[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=256)
            h = mdl(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            e = ((h * m).sum(1) / m.sum(1)).numpy()  # masked mean, NOT CLS
            out.update(zip(keys[i : i + 32], e))
    np.save(cache, out, allow_pickle=True)
    return out


class Feats:
    """Holds the three blocks; fold-wise assembly does imputation + PCA on train only."""

    def __init__(self, df, emb):
        """Build the RDKit, formulation and (optional) ChemBERTa feature blocks for the whole dataset."""
        self.df = df.reset_index(drop=True)
        self.rd = rdkit_block(self.df)
        self.form = formulation_block(self.df)
        self.emb = None
        if emb is not None:
            self.emb = np.vstack([emb[k] for k in self.df.inchikey])

    def build(self, tr, te, rungs):
        """rungs subset of {'rd','form','emb'}; returns DataFrames Xtr, Xte."""
        parts_tr, parts_te = [], []
        for name in ("rd", "form"):
            if name in rungs:
                B = self.rd if name == "rd" else self.form
                med = B.iloc[tr].median().fillna(0)
                parts_tr.append(B.iloc[tr].fillna(med))
                parts_te.append(B.iloc[te].fillna(med))
        if "emb" in rungs:
            # PCA fit on the unique TRAIN molecules only, then applied to all rows
            keys_tr = self.df.inchikey.iloc[tr]
            first = ~keys_tr.duplicated().values
            n = min(N_PCA, int(first.sum()) - 1, self.emb.shape[1])
            pca = PCA(n_components=max(n, 1), random_state=SEED).fit(self.emb[tr][first])
            cols = [f"pc{i}" for i in range(pca.n_components_)]
            parts_tr.append(pd.DataFrame(pca.transform(self.emb[tr]), columns=cols))
            parts_te.append(pd.DataFrame(pca.transform(self.emb[te]), columns=cols))
        Xtr = pd.concat([p.reset_index(drop=True) for p in parts_tr], axis=1)
        Xte = pd.concat([p.reset_index(drop=True) for p in parts_te], axis=1)
        return Xtr, Xte


# ------------------------------------------------------------------ models
def fit_predict(kind, Xtr, ytr, Xte):
    """Fit one model kind ('mean', 'ridge' or LightGBM) on the training rows and predict the test rows."""
    if kind == "mean":
        return np.full(len(Xte), ytr.mean())
    if kind == "ridge":
        sc = StandardScaler().fit(Xtr)
        return Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
    return lgb.LGBMRegressor(**PARAMS).fit(Xtr, ytr).predict(Xte)


def cv_score(feats, y, splits, kind, rungs):
    """Cross-validate one model over the given splits; returns (mean RMSE, RMSE sd, mean R2, out-of-fold predictions)."""
    oof = np.full(len(y), np.nan)
    rm, r2 = [], []
    for tr, te in splits:
        Xtr, Xte = (
            feats.build(tr, te, rungs)
            if rungs
            else (pd.DataFrame(index=range(len(tr))), pd.DataFrame(index=range(len(te))))
        )
        p = fit_predict(kind, Xtr, y[tr], Xte)
        oof[te] = p
        rm.append(mean_squared_error(y[te], p) ** 0.5)
        r2.append(r2_score(y[te], p) if len(te) > 1 else np.nan)
    return np.mean(rm), np.std(rm), np.nanmean(r2), oof


def quantile_band(feats, y, groups, tr, te, rungs, rng):
    """Raw quantile band and CQR band for one outer fold."""
    # raw: fit on full training fold
    Xtr, Xte = feats.build(tr, te, rungs)
    raw = {}
    for a in (ALPHA_LO, ALPHA_HI):
        raw[a] = lgb.LGBMRegressor(objective="quantile", alpha=a, **PARAMS).fit(Xtr, y[tr]).predict(Xte)
    P = np.sort(np.column_stack([raw[ALPHA_LO], raw[ALPHA_HI]]), axis=1)
    raw_lo, raw_hi = P[:, 0], P[:, 1]

    # CQR: split training into fit / calibration RESPECTING COMPOUND GROUPS
    g_tr = groups[tr]
    uq = np.unique(g_tr)
    rng.shuffle(uq)
    cal_g = set(uq[: max(len(uq) // 3, 1)])
    is_cal = np.array([g in cal_g for g in g_tr])
    fit_i, cal_i = tr[~is_cal], tr[is_cal]
    Xf, Xc = feats.build(fit_i, cal_i, rungs)
    _, Xt2 = feats.build(fit_i, te, rungs)
    q = {
        a: lgb.LGBMRegressor(objective="quantile", alpha=a, **PARAMS).fit(Xf, y[fit_i])
        for a in (ALPHA_LO, ALPHA_HI)
    }

    def band(X):
        """Sorted (lower, upper) quantile predictions for X."""
        B = np.sort(np.column_stack([q[ALPHA_LO].predict(X), q[ALPHA_HI].predict(X)]), axis=1)
        return B[:, 0], B[:, 1]

    lo_c, hi_c = band(Xc)
    E = np.maximum(lo_c - y[cal_i], y[cal_i] - hi_c)
    k = int(np.ceil((len(cal_i) + 1) * TARGET_COV)) - 1
    Q = np.sort(E)[min(k, len(E) - 1)]
    lo, hi = band(Xt2)
    return raw_lo, raw_hi, lo - Q, hi + Q, Q


def cluster_boot(vals, clusters, n=2000, seed=SEED):
    """Bootstrap mean of vals resampling whole clusters (papers)."""
    rng = np.random.default_rng(seed)
    cl = pd.Series(vals).groupby(clusters).agg(["sum", "count"])
    s, c = cl["sum"].values, cl["count"].values
    idx = rng.integers(0, len(cl), (n, len(cl)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(m, [2.5, 97.5])


# ------------------------------------------------------------------ main
def main():
    """CLI: ablation ladder under compound-held-out and random CV, raw vs conformal intervals, marine subgroup; writes results/."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset.csv")
    ap.add_argument("--out", default="results/")
    ap.add_argument("--no-chemberta", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df = pd.read_csv(args.data).reset_index(drop=True)
    y = df.ln_rer.values
    groups = df.inchikey.values
    print(
        f"{len(df)} rows | {len(set(groups))} molecules | {df.pmcid.nunique()} papers | "
        f"{int(df.marine.sum())} marine rows"
    )

    emb = None
    if not args.no_chemberta:
        try:
            emb = chemberta_embeddings(df, out / "chemberta_cache.npy")
        except Exception as e:
            print(f"ChemBERTa unavailable ({type(e).__name__}: {e}); skipping embedding rungs")
    feats = Feats(df, emb)

    gsplits = list(GroupKFold(n_splits=args.folds).split(df, y, groups))
    rsplits = list(KFold(n_splits=args.folds, shuffle=True, random_state=SEED).split(df))

    ladder = [
        ("predict-the-mean", "mean", set()),
        ("formulation only + LGBM", "lgbm", {"form"}),
        ("RDKit + formulation + LGBM", "lgbm", {"rd", "form"}),
    ]
    if emb is not None:
        ladder += [
            ("ChemBERTa + formulation + ridge", "ridge", {"emb", "form"}),
            ("ChemBERTa + RDKit + form + LGBM", "lgbm", {"emb", "rd", "form"}),
        ]

    rows, oofs = [], {}
    for name, kind, rungs in ladder:
        rm, sd, r2, oof = cv_score(feats, y, gsplits, kind, rungs)
        rrm, _, rr2, _ = cv_score(feats, y, rsplits, kind, rungs)
        rows.append(
            dict(
                model=name, grouped_rmse=rm, grouped_rmse_sd=sd, grouped_r2=r2, random_rmse=rrm, random_r2=rr2
            )
        )
        oofs[name] = oof
        print(
            f"{name:34s} compound-held-out RMSE {rm:.3f}±{sd:.3f} R2 {r2:6.3f} | random-split RMSE {rrm:.3f} R2 {rr2:6.3f}"
        )
    abl = pd.DataFrame(rows)
    abl.to_csv(out / "ablation.csv", index=False)

    # best non-baseline rung (by grouped RMSE) drives the uncertainty + subgroup work
    best = abl.iloc[1:].sort_values("grouped_rmse").iloc[0]
    best_rungs = next(r for n, k, r in ladder if n == best.model)
    print(f"\nbest rung: {best.model}  (baseline RMSE {abl.grouped_rmse.iloc[0]:.3f})")
    if best.grouped_rmse >= abl.grouped_rmse.iloc[0]:
        print("  NOTE: best model does NOT beat predict-the-mean. Report that; it is a result.")

    # ---- quantiles: raw vs conformal, pooled over held-out folds
    rng = np.random.default_rng(SEED)
    n = len(df)
    rlo, rhi, clo, chi = (np.full(n, np.nan) for _ in range(4))
    for tr, te in gsplits:
        a, b, c, d, _ = quantile_band(feats, y, groups, tr, te, best_rungs, rng)
        rlo[te], rhi[te], clo[te], chi[te] = a, b, c, d
    cov_raw = np.mean((y >= rlo) & (y <= rhi))
    w_raw = np.mean(rhi - rlo)
    cov_cqr = np.mean((y >= clo) & (y <= chi))
    w_cqr = np.mean(chi - clo)
    txt = (
        f"nominal coverage target: {TARGET_COV:.0%}\n"
        f"raw quantile models      coverage {cov_raw:.1%}   mean width {w_raw:.3f}\n"
        f"+ conformal calibration  coverage {cov_cqr:.1%}   mean width {w_cqr:.3f}\n"
        f"(model: {best.model}; compound-held-out, pooled over {args.folds} folds, n={n})\n"
    )
    print("\n" + txt)
    (out / "coverage.txt").write_text(txt)

    mid = oofs[best.model]
    pd.DataFrame(
        dict(
            pmcid=df.pmcid,
            inchikey=df.inchikey,
            drug=df.drug_name,
            carrier_class=df.carrier_class,
            marine=df.marine,
            y=y,
            pred=mid,
            raw_lo=rlo,
            raw_hi=rhi,
            cqr_lo=clo,
            cqr_hi=chi,
        )
    ).to_csv(out / "oof_predictions.csv", index=False)

    # ---- prespecified marine subgroup
    sub = []
    for lab, mask in (("marine", df.marine == 1), ("non-marine", df.marine == 0)):
        m = mask.values
        if m.sum() < 3:
            continue
        se = (y[m] - mid[m]) ** 2
        rmse = np.sqrt(se.mean())
        lo_, hi_ = cluster_boot(se, df.pmcid.values[m])
        ml, mh = cluster_boot(y[m], df.pmcid.values[m])
        sub.append(
            dict(
                group=lab,
                n=int(m.sum()),
                mean_ln_rer=y[m].mean(),
                mean_ln_rer_ci_lo=ml,
                mean_ln_rer_ci_hi=mh,
                heldout_rmse=rmse,
                rmse_ci_lo=np.sqrt(lo_),
                rmse_ci_hi=np.sqrt(hi_),
                cqr_coverage=np.mean((y[m] >= clo[m]) & (y[m] <= chi[m])),
            )
        )
    sub = pd.DataFrame(sub)
    sub.to_csv(out / "marine_subgroup.csv", index=False)
    print("marine subgroup (prespecified; paper-level cluster bootstrap CIs):")
    print(sub.round(3).to_string(index=False))

    # carrier breakdown (descriptive fallback)
    print("\nln(RER) by carrier class:")
    print(df.groupby("carrier_class").ln_rer.agg(["count", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
