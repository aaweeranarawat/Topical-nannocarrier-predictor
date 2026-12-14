"""Interval grid for the demo widget and the evidence-gap map.
For every carrier class x comparator type x skin model seen in the data: point prediction + 80% conformal band from the
formulation-only LightGBM quantile model, with skin-model-conditional (Mondrian) calibration (skin model chosen because it
had the largest coverage gap under global calibration, see results/mondrian.txt). Particle size, zeta, PDI, EE and timepoint
are treated as UNKNOWN (missing, imputed); reporting unit is averaged over its observed frequencies. Bands are averaged over
REPS random molecule-level calibration splits. NOTE: the point prediction does not beat predicting the mean (results/ablation.csv).
    python interval_grid.py -> results/interval_grid.csv, results/gap_map.csv, results/gap_map.md
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import numpy as np
import pandas as pd
import model as M
from mondrian import qhat, group_q, band, fold_scores

REPS, MIN_CAL = 10, 10
d = pd.read_csv("dataset.csv").reset_index(drop=True)
y, groups, n = d.ln_rer.values, d.inchikey.values, len(d)

carriers = sorted(d.carrier_class.unique())
comps = sorted(d.comparator_type.unique())
skins = sorted(d.skin_model.unique())
units = d.retention_unit.value_counts(normalize=True)
grid = pd.DataFrame(
    [(c, p, s, u) for c in carriers for p in comps for s in skins for u in units.index],
    columns=["carrier_class", "comparator_type", "skin_model", "retention_unit"],
)
for c in M.NUMERIC:
    grid[c] = np.nan
    grid[f"{c}__missing"] = 1
for c in ["smiles_final", "inchikey", "pmcid"]:
    grid[c] = np.nan
grid["ln_rer"] = 0.0
ext = pd.concat([d, grid], ignore_index=True)
feats = M.Feats(ext, None)
tr_all = np.arange(n)
te_grid = np.arange(n, len(ext))
rungs = {"form"}

lo_s, hi_s = [], []
for rep in range(REPS):
    rng = np.random.default_rng(2000 + rep)
    q, fit_i, cal_i = fold_scores(feats, y, groups, tr_all, rng, rungs)
    Xf, Xc = feats.build(fit_i, cal_i, rungs)
    _, Xg = feats.build(fit_i, te_grid, rungs)
    clo, chi = band(q, Xc)
    E = np.maximum(clo - y[cal_i], y[cal_i] - chi)
    Qg = qhat(E)
    Qm = group_q(E, d.skin_model.values[cal_i], Qg, MIN_CAL)
    glo, ghi = band(q, Xg)
    qt = np.array([Qm.get(s, Qg) for s in grid.skin_model])
    lo_s.append(glo - qt)
    hi_s.append(ghi + qt)
grid["lo"], grid["hi"] = np.mean(lo_s, axis=0), np.mean(hi_s, axis=0)
Xa, Xg = feats.build(tr_all, te_grid, rungs)
grid["pred"] = M.fit_predict("lgbm", Xa, y, Xg)

grid["w"] = grid.retention_unit.map(units)
agg = (
    grid.assign(pred=grid.pred * grid.w, lo=grid.lo * grid.w, hi=grid.hi * grid.w)
    .groupby(["carrier_class", "comparator_type", "skin_model"], as_index=False)[["pred", "lo", "hi", "w"]]
    .sum()
)
for c in ["pred", "lo", "hi"]:
    agg[c] = agg[c] / agg.w
agg = agg.drop(columns="w")
agg["width"] = agg.hi - agg.lo

cnt = lambda cols: (
    d.groupby(cols)
    .agg(n_rows=("ln_rer", "size"), n_papers=("pmcid", "nunique"), obs_mean=("ln_rer", "mean"))
    .reset_index()
)
agg = agg.merge(cnt(["carrier_class", "comparator_type", "skin_model"]), how="left").fillna(
    {"n_rows": 0, "n_papers": 0}
)
cc = cnt(["carrier_class", "comparator_type"]).rename(
    columns={"n_rows": "n_rows_cc", "n_papers": "n_papers_cc", "obs_mean": "obs_mean_cc"}
)
agg = agg.merge(cc, how="left").fillna({"n_rows_cc": 0, "n_papers_cc": 0})
agg["marine"] = agg.carrier_class.isin(
    M.__dict__.get("MARINE", ["chitosan", "alginate", "chitosan_alginate", "carrageenan", "fucoidan"])
).astype(int)
agg.round(4).to_csv("results/interval_grid.csv", index=False)
print(
    "grid rows:",
    len(agg),
    "| with >=1 observed row:",
    int((agg.n_rows > 0).sum()),
    "| mean width",
    round(agg.width.mean(), 2),
)

# ---- evidence-gap map: carrier x comparator (skin averaged by observed frequency)
sw = d.skin_model.value_counts(normalize=True)
agg["sw"] = agg.skin_model.map(sw)
gp = (
    agg.assign(width=agg.width * agg.sw, pred=agg.pred * agg.sw)
    .groupby(["carrier_class", "comparator_type"], as_index=False)[["width", "pred"]]
    .sum()
)
gp = gp.merge(cc, how="left").fillna({"n_rows_cc": 0, "n_papers_cc": 0})
tot = d.carrier_class.value_counts()
gp["carrier_rows"] = gp.carrier_class.map(tot)
ctot = d.comparator_type.value_counts()
gp = gp[
    (gp.carrier_rows >= 5) & (gp.comparator_type.map(ctot) >= 30)
].copy()  # main comparators only; rare vehicles are not a useful 'gap'

gp["marine"] = gp.carrier_class.isin(
    ["chitosan", "alginate", "chitosan_alginate", "carrageenan", "fucoidan"]
).astype(int)
gp["priority"] = gp.width / np.sqrt(gp.n_papers_cc + 1)
gp = gp.sort_values(["priority"], ascending=False).reset_index(drop=True)
gp.round(3).to_csv("results/gap_map.csv", index=False)
top = gp.head(15)
md = [
    "# Evidence-gap map: carrier x comparator",
    "",
    "Priority = mean 80% interval width (ln units, skin model averaged) / sqrt(papers + 1). High = wide interval and little evidence.",
    "Carriers with fewer than 5 rows and comparators with fewer than 30 rows (ointment, conventional_other) are excluded. Interval widths differ little across cells, so ranking is driven mostly by paper count.",
    "",
    "| carrier | comparator | papers | rows | width | priority | marine |",
    "|---|---|---:|---:|---:|---:|:-:|",
]
for _, r in top.iterrows():
    md.append(
        f"| {r.carrier_class} | {r.comparator_type} | {int(r.n_papers_cc)} | {int(r.n_rows_cc)} | {r.width:.2f} | {r.priority:.2f} | {'yes' if r.marine else ''} |"
    )
md += [
    "",
    "## Marine carriers x main comparators",
    "",
    "| carrier | comparator | papers | rows | width |",
    "|---|---|---:|---:|---:|",
]
for _, r in gp[gp.marine == 1].sort_values(["carrier_class", "comparator_type"]).iterrows():
    md.append(
        f"| {r.carrier_class} | {r.comparator_type} | {int(r.n_papers_cc)} | {int(r.n_rows_cc)} | {r.width:.2f} |"
    )
open("results/gap_map.md", "w").write("\n".join(md))
print("\n".join(md))
print(
    "\nmarine cells in the top 15:",
    int(top.marine.sum()),
    "| cells with zero papers overall:",
    int((gp.n_papers_cc == 0).sum()),
    "of",
    len(gp),
)
