"""Builds docs/index.html: a self-contained static dashboard (opens from a git clone, works on GitHub Pages / Render static).
Data is embedded in the page, so no server is needed except for the live 'Ask' tab (python serve.py).
    python build_site.py
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import json
import os
import re
import shutil
import numpy as np
import pandas as pd

d = pd.read_csv("dataset.csv")
o = pd.read_csv("results/oof_predictions.csv")
abl = pd.read_csv("results/ablation.csv")
sub = pd.read_csv("results/marine_subgroup.csv")
mond = pd.read_csv("results/mondrian.csv")
grid = pd.read_csv("results/interval_grid.csv")
gp = pd.read_csv("results/gap_map.csv")
icc = json.load(open("results/mixed_effects.json"))
assert (d.pmcid.values == o.pmcid.values).all()
UNIT = {
    "ug_cm2": "µg/cm²",
    "ug_g_tissue": "µg/g tissue",
    "percent_applied_dose": "% applied dose",
    "fold_change_only": "fold change",
}
RAG = json.load(open("out/rag_explanations.json")) if os.path.exists("out/rag_explanations.json") else {}
cl = lambda x: (
    None
    if (x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)))
    else (round(float(x), 4) if isinstance(x, (float, np.floating)) else x)
)

rows = []
for i, r in d.iterrows():
    rg = RAG.get(f"{r.pmcid}|{r.drug_clean}|{r.carrier_class}")
    why = None
    if rg and rg["claims"]:
        why = dict(
            text=rg["explanation"],
            answerable=rg["answerable"],
            claims=[
                dict(
                    q=c["quote"], same=c["chunk_id"].split("#")[0] == r.pmcid, pmc=c["chunk_id"].split("#")[0]
                )
                for c in rg["claims"]
            ],
        )
    perm = (
        (r.permeation_nanocarrier / r.permeation_comparator)
        if (
            pd.notna(r.permeation_nanocarrier)
            and pd.notna(r.permeation_comparator)
            and r.permeation_comparator > 0
            and r.permeation_nanocarrier > 0
        )
        else None
    )
    rows.append(
        dict(
            id=i,
            pmc=r.pmcid,
            drug=str(r.drug_name),
            carrier=r.carrier_class,
            material=str(r.carrier_material),
            comp=r.comparator_type,
            skin=r.skin_model,
            unit=UNIT[r.retention_unit],
            fold=int(r.retention_unit == "fold_change_only"),
            nano=cl(r.retention_nanocarrier),
            ref=cl(r.retention_comparator),
            pmn=cl(r.sd_nano),
            pmc_=cl(r.sd_comp),
            errt=r.err_type,
            nrep=cl(r.n_rep),
            se=cl(r.se_ln_rer),
            rel=cl(r.relerr_ln_rer),
            rer=cl(r.rer),
            ln=cl(r.ln_rer),
            marine=int(r.marine),
            t=cl(r.timepoint_h),
            size=cl(r.particle_size_nm),
            zeta=cl(r.zeta_potential_mv),
            pdi=cl(r.pdi),
            ee=cl(r.encapsulation_efficiency_pct),
            lo=cl(o.cqr_lo[i]),
            hi=cl(o.cqr_hi[i]),
            rlo=cl(o.raw_lo[i]),
            rhi=cl(o.raw_hi[i]),
            pred=cl(o.pred[i]),
            perm=cl(perm),
            sr=cl(r.rer / perm if perm else None),
            quote=re.sub(r"\s+", " ", str(r.evidence_quote)).strip()[:900],
            why=why,
        )
    )

cs = (
    d.groupby("carrier_class")
    .ln_rer.agg(["count", "mean", "sem"])
    .reset_index()
    .rename(columns={"carrier_class": "carrier"})
)
cs["marine"] = cs.carrier.isin(
    ["chitosan", "alginate", "chitosan_alginate", "carrageenan", "fucoidan"]
).astype(int)
cov = lambda lo, hi: float(np.mean((o.y >= o[lo]) & (o.y <= o[hi])))
stats = dict(
    n=len(d),
    mols=int(d.inchikey.nunique()),
    papers=int(d.pmcid.nunique()),
    marine_n=int(d.marine.sum()),
    marine_papers=int(d[d.marine == 1].pmcid.nunique()),
    cov_raw=cov("raw_lo", "raw_hi"),
    cov_cqr=cov("cqr_lo", "cqr_hi"),
    w_raw=float((o.raw_hi - o.raw_lo).mean()),
    w_cqr=float((o.cqr_hi - o.cqr_lo).mean()),
    mean_ln=float(d.ln_rer.mean()),
    baseline=float(abl.grouped_rmse.iloc[0]),
    share_gt1=float((d.rer > 1).mean()),
    pm_rows=int(d.relerr_ln_rer.notna().sum()),
    perm_rows=int(sum(1 for r in rows if r["perm"])),
)
G = [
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
        obs=cl(r.obs_mean),
    )
    for r in grid.itertuples()
]
GAP = [
    dict(
        c=r.carrier_class,
        p=r.comparator_type,
        papers=int(r.n_papers_cc),
        rows=int(r.n_rows_cc),
        width=round(float(r.width), 3),
        marine=int(r.marine),
        pri=round(float(r.priority), 3),
    )
    for r in gp.itertuples()
]

ex = []
if os.path.exists("results/agent_eval.json"):
    ev = json.load(open("results/agent_eval.json"))["results"]
    pick = [
        "size",
        "chitosan-solution",
        "chitosan-gel",
        "marine",
        "model-quality",
        "errorbars",
        "gaps",
        "variance",
        "mechanism",
        "advice",
    ]
    for r in sorted((r for r in ev if r["id"] in pick), key=lambda r: pick.index(r["id"])):
        ex.append(
            dict(
                q=r["question"],
                a=r["answer"],
                verified=r["verified"],
                sec=r["seconds"],
                trace=[
                    dict(tool=t["tool"], args=t["args"], result=json.dumps(t["result"])[:1100])
                    for t in r["trace"]
                ],
            )
        )
agent_summary = (
    json.load(open("results/agent_eval.json"))["summary"]
    if os.path.exists("results/agent_eval.json")
    else None
)

payload = dict(
    rows=rows,
    stats=stats,
    grid=G,
    gap=GAP,
    mond=mond.round(4).to_dict("records"),
    icc=icc,
    ablation=abl.round(3).to_dict("records"),
    marine=sub.round(3).to_dict("records"),
    carriers=cs.round(3).to_dict("records"),
    examples=ex,
    agent=agent_summary,
)


def scrub(o):
    """Recursively replace NaN/inf floats with None so json.dumps(allow_nan=False) succeeds."""
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items()}
    if isinstance(o, list):
        return [scrub(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


data_js = json.dumps(scrub(payload), ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
html = open("site_template.html", encoding="utf-8").read().replace("__DATA__", data_js)
os.makedirs("docs/data", exist_ok=True)
open("docs/index.html", "w", encoding="utf-8").write(html)
for f in ("dataset.csv", "results/interval_grid.csv", "results/gap_map.csv"):
    shutil.copy(f, f"docs/data/{os.path.basename(f)}")
print(f"docs/index.html {len(html) // 1024} KB | {len(rows)} rows | {len(ex)} recorded answers")
