"""Builds index.html (self-contained demo, real data embedded) and spot_check.md.

python3 build_demo.py
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import json
import os
import re

import numpy as np
import pandas as pd

d = pd.read_csv("dataset.csv")
o = pd.read_csv("results/oof_predictions.csv")
abl = pd.read_csv("results/ablation.csv")
sub = pd.read_csv("results/marine_subgroup.csv")
assert (d.pmcid.values == o.pmcid.values).all()

cov_raw = float(np.mean((o.y >= o.raw_lo) & (o.y <= o.raw_hi)))
cov_cqr = float(np.mean((o.y >= o.cqr_lo) & (o.y <= o.cqr_hi)))
w_raw = float((o.raw_hi - o.raw_lo).mean())
w_cqr = float((o.cqr_hi - o.cqr_lo).mean())
UNIT = {
    "ug_cm2": "µg/cm²",
    "ug_g_tissue": "µg/g tissue",
    "percent_applied_dose": "% applied dose",
    "fold_change_only": "fold change",
}


def clean(x):
    """NaN -> None so the value serialises to JSON."""
    return None if (isinstance(x, float) and np.isnan(x)) else x


RAG = json.load(open("out/rag_explanations.json")) if os.path.exists("out/rag_explanations.json") else {}
rows = []
for i, r in d.iterrows():
    rg = RAG.get(f"{r.pmcid}|{r.drug_clean}|{r.carrier_class}")
    q = re.sub(r"\s+", " ", str(r.evidence_quote)).strip()
    rows.append(
        dict(
            id=i,
            pmc=r.pmcid,
            drug=str(r.drug_name),
            carrier=r.carrier_class,
            material=str(r.carrier_material),
            comp=r.comparator_type.replace("_", " "),
            skin=r.skin_model.replace("_", " "),
            unit=UNIT[r.retention_unit],
            nano=float(r.retention_nanocarrier),
            ref=float(r.retention_comparator),
            rer=float(r.rer),
            ln=float(r.ln_rer),
            marine=int(r.marine),
            t=clean(r.timepoint_h),
            lo=float(o.cqr_lo[i]),
            hi=float(o.cqr_hi[i]),
            rlo=float(o.raw_lo[i]),
            rhi=float(o.raw_hi[i]),
            pred=float(o.pred[i]),
            quote=q[:700],
            why=(
                dict(
                    text=rg["explanation"],
                    answerable=rg["answerable"],
                    claims=[
                        dict(
                            id=c["chunk_id"],
                            q=c["quote"],
                            same=c["chunk_id"].split("#")[0] == r.pmcid,
                            pmc=c["chunk_id"].split("#")[0],
                        )
                        for c in rg["claims"]
                    ],
                )
                if rg and rg["claims"]
                else None
            ),
        )
    )

carrier_stats = (
    d.groupby("carrier_class")
    .ln_rer.agg(["count", "mean", "sem"])
    .reset_index()
    .rename(columns={"carrier_class": "carrier"})
)
carrier_stats["marine"] = carrier_stats.carrier.isin(
    ["chitosan", "alginate", "chitosan_alginate", "carrageenan", "fucoidan"]
).astype(int)

payload = dict(
    rows=rows,
    ablation=abl.round(3).to_dict("records"),
    marine=sub.round(3).to_dict("records"),
    carriers=carrier_stats.round(3).to_dict("records"),
    stats=dict(
        n=len(d),
        mols=int(d.inchikey.nunique()),
        papers=int(d.pmcid.nunique()),
        marine_n=int(d.marine.sum()),
        marine_papers=int(d[d.marine == 1].pmcid.nunique()),
        cov_raw=cov_raw,
        cov_cqr=cov_cqr,
        w_raw=w_raw,
        w_cqr=w_cqr,
        mean_ln=float(d.ln_rer.mean()),
        baseline=float(abl.grouped_rmse.iloc[0]),
    ),
)

# ---- additions: widget grid, per-group coverage, ICC, evidence gaps (all read from results/)
g = pd.read_csv("results/interval_grid.csv")
grid = [
    dict(
        c=r.carrier_class,
        p=r.comparator_type,
        s=r.skin_model,
        pred=round(r.pred, 3),
        lo=round(r.lo, 3),
        hi=round(r.hi, 3),
        n=int(r.n_rows),
        np=int(r.n_papers),
        ncc=int(r.n_rows_cc),
        npcc=int(r.n_papers_cc),
        obs=None if pd.isna(r.obs_mean) else round(float(r.obs_mean), 3),
    )
    for r in g.itertuples()
]
mond = pd.read_csv("results/mondrian.csv").round(4).to_dict("records")
icc = json.load(open("results/mixed_effects.json"))
gp = pd.read_csv("results/gap_map.csv")
gap = [
    dict(
        carrier=r.carrier_class,
        comp=r.comparator_type,
        papers=int(r.n_papers_cc),
        rows=int(r.n_rows_cc),
        width=float(r.width),
        marine=int(r.marine),
    )
    for r in pd.concat([gp.head(10), gp[(gp.marine == 1) & ~gp.index.isin(gp.head(10).index)]]).itertuples()
]
payload.update(grid=grid, mond=mond, icc=icc, gap=gap)
data_js = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

html = open("demo_template.html", encoding="utf-8").read().replace("__DATA__", data_js)
open("index.html", "w", encoding="utf-8").write(html)
print("index.html:", len(html) // 1024, "KB,", len(rows), "rows")

# ---------------------------------------------------------------- spot-check sheet
rng = np.random.default_rng(7)
parts = []
for unit, k in (("fold_change_only", 6), ("ug_cm2", 6), ("percent_applied_dose", 5), ("ug_g_tissue", 3)):
    s = d[d.retention_unit == unit]
    parts.append(s.sample(min(k, len(s)), random_state=int(rng.integers(1e6))))
sp = pd.concat(parts)
lines = [
    "# Spot-check sheet (20 rows)\n",
    "For each row open the paper, find the quote, and tick the boxes. Any 'no' = an extraction error; "
    "record it and tell me, so the error rate can go in the methods.\n",
    "Checks: (a) both numbers appear as stated  (b) nanocarrier/comparator not swapped  "
    "(c) unit is right  (d) it is SKIN retention, not permeation/release/EE  (e) comparator is a conventional vehicle\n",
]
for n, (_, r) in enumerate(sp.iterrows(), 1):
    q = re.sub(r"\s+", " ", str(r.evidence_quote))[:600]
    lines += [
        f"\n## {n}. {r.pmcid} — {r.drug_name} / {r.carrier_class}",
        f"https://pmc.ncbi.nlm.nih.gov/articles/{r.pmcid}/",
        f"- extracted: nanocarrier **{r.retention_nanocarrier:g}** vs comparator **{r.retention_comparator:g}** "
        f"({UNIT[r.retention_unit]}, comparator: {r.comparator_type}, skin: {r.skin_model}) -> RER {r.rer:.2f}",
        f"- quote: > {q}",
        "- [ ] a numbers  [ ] b arms  [ ] c unit  [ ] d skin retention  [ ] e comparator   notes: ",
    ]
open("spot_check.md", "w", encoding="utf-8").write("\n".join(lines))
print("spot_check.md: 20 rows")
