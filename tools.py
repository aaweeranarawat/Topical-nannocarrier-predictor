"""Deterministic tools the 'ask the dataset' agent can call. Everything is computed from files in this folder;
no tool calls an API. Outputs are compact JSON so a local 35B model can read them.

    dataset.csv, results/interval_grid.csv, results/gap_map.csv, results/mondrian.csv, results/mixed_effects.json,
    results/ablation.csv, results/coverage.txt, results/pubbias.txt, results/selectivity.txt, out/rag_explanations.json,
    results/rag_index.pkl (optional; `python rag.py build`)
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results")
UNIT = {
    "ug_cm2": "ug/cm2",
    "ug_g_tissue": "ug/g tissue",
    "percent_applied_dose": "% applied dose",
    "fold_change_only": "fold change only",
}
MARINE = ["chitosan", "alginate", "chitosan_alginate", "carrageenan", "fucoidan"]


@lru_cache(None)
def D():
    """The dataset with a row_id column (cached)."""
    d = pd.read_csv("dataset.csv").reset_index(names="row_id")
    return d


@lru_cache(None)
def grid():
    """Interval grid: carrier x comparator x skin model (cached)."""
    return pd.read_csv(R / "interval_grid.csv")


@lru_cache(None)
def gaps():
    """Evidence-gap table: carrier x comparator (cached)."""
    return pd.read_csv(R / "gap_map.csv")


@lru_cache(None)
def rag_expl():
    """Retrieved row explanations, if built (cached)."""
    p = Path("out/rag_explanations.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _clean(o):
    """Make a tool result JSON-safe: round floats to 4 d.p., NaN -> None, numpy types -> Python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 3)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _norm(v):
    """Lower-case a label and join words with underscores."""
    return re.sub(r"[\s\-]+", "_", str(v).strip().lower())


def _match(v, options):
    """case/space-insensitive match to an allowed value; returns (value|None, options)"""
    n = _norm(v)
    for o in options:
        if _norm(o) == n:
            return o
    sub = [o for o in options if n and n in _norm(o)]
    return sub[0] if len(sub) == 1 else None


def _filter(d, f):
    """f: carrier, comparator, skin_model, drug, marine (bool), unit. Returns (df, error)"""
    f = {k: v for k, v in (f or {}).items() if v not in (None, "", [])}
    for key, col in (
        ("carrier", "carrier_class"),
        ("comparator", "comparator_type"),
        ("skin_model", "skin_model"),
        ("unit", "retention_unit"),
    ):
        if key in f:
            opts = sorted(d[col].unique())
            m = _match(f[key], opts)
            if m is None:
                return None, {"error": f"unknown {key} '{f[key]}'", "valid_values": opts}
            d = d[d[col] == m]
    if "drug" in f:
        d = d[
            d.drug_clean.str.contains(re.escape(str(f["drug"]).lower()), na=False)
            | d.drug_name.str.lower().str.contains(re.escape(str(f["drug"]).lower()), na=False)
        ]
    if "marine" in f:
        d = d[d.marine == (1 if f["marine"] in (True, "true", "True", 1) else 0)]
    if "pmcid" in f:
        d = d[d.pmcid.str.upper() == str(f["pmcid"]).upper()]
    return d, None


def _boot_ci(vals, clusters, B=2000, seed=0):
    """Paper-cluster bootstrap 95% interval for the mean of vals."""
    rng = np.random.default_rng(seed)
    cl = pd.Series(vals).groupby(np.asarray(clusters)).agg(["sum", "count"])
    s, c = cl["sum"].values, cl["count"].values
    idx = rng.integers(0, len(cl), (B, len(cl)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(m, [2.5, 97.5])


def _row_brief(r):
    """Compact view of one comparison for list results."""
    o = dict(
        row_id=int(r.row_id),
        pmcid=r.pmcid,
        drug=r.drug_name,
        carrier=r.carrier_class,
        comparator=r.comparator_type,
        skin_model=r.skin_model,
        nanocarrier=r.retention_nanocarrier,
        comparator_value=r.retention_comparator,
        unit=UNIT[r.retention_unit],
        rer=r.rer,
        ln_rer=r.ln_rer,
    )
    if pd.notna(r.sd_nano):
        o["pm_nanocarrier"] = r.sd_nano
        o["pm_comparator"] = r.sd_comp
    return o


# ------------------------------------------------------------------ tools
def dataset_overview():
    """Size and composition of the dataset and the definition of RER."""
    d = D()
    return _clean(
        dict(
            rows=len(d),
            papers=d.pmcid.nunique(),
            molecules=d.inchikey.nunique(),
            marine_rows=int(d.marine.sum()),
            marine_papers=d[d.marine == 1].pmcid.nunique(),
            rows_by_carrier=d.carrier_class.value_counts().to_dict(),
            rows_by_comparator=d.comparator_type.value_counts().to_dict(),
            rows_by_skin_model=d.skin_model.value_counts().to_dict(),
            definition="RER = drug retained in skin with the nanocarrier / with a conventional comparator. ln RER = natural log; 0 means no benefit.",
            mean_ln_rer=d.ln_rer.mean(),
            share_rer_above_1=(d.rer > 1).mean(),
        )
    )


def summarize(carrier=None, comparator=None, skin_model=None, drug=None, marine=None, group_by=None):
    """Statistics for the rows matching the filters, with an optional breakdown by carrier, comparator or skin model."""
    d, err = _filter(
        D(), dict(carrier=carrier, comparator=comparator, skin_model=skin_model, drug=drug, marine=marine)
    )
    if err:
        return err
    if len(d) == 0:
        return {"rows": 0, "note": "no rows match these filters"}
    lo, hi = _boot_ci(d.ln_rer.values, d.pmcid.values) if d.pmcid.nunique() > 1 else (np.nan, np.nan)
    out = dict(
        rows=len(d),
        papers=d.pmcid.nunique(),
        molecules=d.inchikey.nunique(),
        mean_ln_rer=d.ln_rer.mean(),
        mean_ln_rer_ci95_paper_bootstrap=[lo, hi],
        geometric_mean_rer=float(np.exp(d.ln_rer.mean())),
        median_rer=d.rer.median(),
        share_rer_above_1=(d.rer > 1).mean(),
        note="CI resamples whole papers (rows within a paper are correlated). Few papers -> wide, unreliable CI."
        if d.pmcid.nunique() < 5
        else None,
    )
    if group_by:
        col = {"carrier": "carrier_class", "comparator": "comparator_type", "skin_model": "skin_model"}.get(
            _norm(group_by)
        )
        if col:
            g = (
                d.groupby(col)
                .agg(rows=("ln_rer", "size"), papers=("pmcid", "nunique"), mean_ln_rer=("ln_rer", "mean"))
                .reset_index()
            )
            g["geometric_mean_rer"] = np.exp(g.mean_ln_rer)
            out["by_" + _norm(group_by)] = g.to_dict("records")
    return _clean(out)


def list_rows(
    carrier=None,
    comparator=None,
    skin_model=None,
    drug=None,
    marine=None,
    pmcid=None,
    sort_by="rer_desc",
    limit=8,
):
    """Individual comparisons matching the filters, sorted, up to 15."""
    d, err = _filter(
        D(),
        dict(
            carrier=carrier,
            comparator=comparator,
            skin_model=skin_model,
            drug=drug,
            marine=marine,
            pmcid=pmcid,
        ),
    )
    if err:
        return err
    d = d.sort_values(
        {"rer_desc": "rer", "rer_asc": "rer", "pmcid": "pmcid"}.get(sort_by, "rer"),
        ascending=sort_by in ("rer_asc", "pmcid"),
    )
    limit = max(1, min(int(limit or 8), 15))
    return _clean(
        dict(
            matching_rows=len(d),
            shown=min(limit, len(d)),
            rows=[_row_brief(r) for r in d.head(limit).itertuples()],
        )
    )


def get_row(row_id):
    """Full detail for one comparison (quote, ± values, formulation, retrieved explanation)."""
    d = D()
    row_id = int(row_id)
    if row_id not in set(d.row_id):
        return {"error": f"row_id {row_id} not found (valid 0..{len(d) - 1})"}
    r = d[d.row_id == row_id].iloc[0]
    o = _row_brief(next(d[d.row_id == row_id].itertuples()))
    o.update(
        evidence_quote=re.sub(r"\s+", " ", str(r.evidence_quote))[:900],
        skin_model=r.skin_model,
        timepoint_h=r.timepoint_h,
        particle_size_nm=r.particle_size_nm,
        zeta_mv=r.zeta_potential_mv,
        pdi=r.pdi,
        encapsulation_efficiency_pct=r.encapsulation_efficiency_pct,
        carrier_material=r.carrier_material,
        error_label_in_paper=r.err_type,
        replicates_n_in_paper=r.n_rep,
        se_ln_rer=r.se_ln_rer,
        judge_note=str(r.judge_reason)[:300],
    )
    ex = rag_expl().get(f"{r.pmcid}|{r.drug_clean}|{r.carrier_class}")
    if ex and ex.get("claims"):
        o["retrieved_explanation"] = dict(
            text=ex["explanation"], quotes=[c["quote"] for c in ex["claims"]][:3]
        )
    return _clean(o)


def predict_interval(carrier, comparator, skin_model):
    """Model centre and 80% conformal interval for a carrier / comparator / skin model, with how much data supports it."""
    g = grid()
    c, p, s = (
        _match(carrier, sorted(g.carrier_class.unique())),
        _match(comparator, sorted(g.comparator_type.unique())),
        _match(skin_model, sorted(g.skin_model.unique())),
    )
    for name, v, col in (
        ("carrier", c, "carrier_class"),
        ("comparator", p, "comparator_type"),
        ("skin_model", s, "skin_model"),
    ):
        if v is None:
            return {"error": f"unknown {name}", "valid_values": sorted(g[col].unique())}
    r = g[(g.carrier_class == c) & (g.comparator_type == p) & (g.skin_model == s)].iloc[0]
    sup = (
        "exact combination observed"
        if r.n_rows > 0
        else "no rows with this skin model, but this carrier-comparator pair was observed"
        if r.n_rows_cc > 0
        else "NEVER OBSERVED: this carrier vs comparator is not in the dataset, the interval is an extrapolation"
    )
    return _clean(
        dict(
            carrier=c,
            comparator=p,
            skin_model=s,
            model_centre_rer=float(np.exp(r.pred)),
            interval80_rer=[float(np.exp(r.lo)), float(np.exp(r.hi))],
            centre_ln_rer=r.pred,
            interval80_ln_rer=[r.lo, r.hi],
            interval_width_ln=r.width,
            rows_exact=int(r.n_rows),
            papers_exact=int(r.n_papers),
            observed_mean_rer_exact=(float(np.exp(r.obs_mean)) if r.n_rows > 0 else None),
            rows_carrier_comparator=int(r.n_rows_cc),
            papers_carrier_comparator=int(r.n_papers_cc),
            support=sup,
            caveat="Particle size, zeta, PDI, EE and time treated as unknown. The model centre is NOT better than the dataset average (held-out RMSE 1.04 vs 0.97); trust the interval and the support counts, not the centre.",
        )
    )


def compare_groups(
    a_carrier=None,
    a_marine=None,
    a_comparator=None,
    a_skin_model=None,
    b_carrier=None,
    b_marine=None,
    b_comparator=None,
    b_skin_model=None,
):
    """Difference in mean ln RER between two groups with a paper-bootstrap CI."""
    d = D()
    A, e1 = _filter(
        d, dict(carrier=a_carrier, marine=a_marine, comparator=a_comparator, skin_model=a_skin_model)
    )
    B, e2 = _filter(
        d, dict(carrier=b_carrier, marine=b_marine, comparator=b_comparator, skin_model=b_skin_model)
    )
    if e1 or e2:
        return e1 or e2
    if len(A) < 2 or len(B) < 2:
        return {"error": "each group needs at least 2 rows", "rows_a": len(A), "rows_b": len(B)}
    rng = np.random.default_rng(0)
    ia = pd.Series(np.arange(len(A))).groupby(A.pmcid.values).apply(list).tolist()
    ib = pd.Series(np.arange(len(B))).groupby(B.pmcid.values).apply(list).tolist()
    ya, yb = A.ln_rer.values, B.ln_rer.values
    diffs = []
    for _ in range(2000):
        pa = np.concatenate([ia[i] for i in rng.integers(0, len(ia), len(ia))])
        pb = np.concatenate([ib[i] for i in rng.integers(0, len(ib), len(ib))])
        diffs.append(ya[pa].mean() - yb[pb].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    diff = ya.mean() - yb.mean()
    return _clean(
        dict(
            group_a=dict(rows=len(A), papers=A.pmcid.nunique(), mean_ln_rer=ya.mean()),
            group_b=dict(rows=len(B), papers=B.pmcid.nunique(), mean_ln_rer=yb.mean()),
            difference_ln_rer_a_minus_b=diff,
            ci95_paper_bootstrap=[lo, hi],
            ratio_of_geometric_means=float(np.exp(diff)),
            distinguishable=bool(lo > 0 or hi < 0),
            note="Distinguishable only if the CI excludes 0. Papers are the resampling unit.",
        )
    )


def evidence_gaps(carrier=None, marine_only=False, limit=8):
    """Carrier x comparator cells with the least evidence."""
    g = gaps()
    if carrier:
        m = _match(carrier, sorted(g.carrier_class.unique()))
        if m is None:
            return {
                "error": "carrier not in gap map (carriers with <5 rows excluded)",
                "valid_values": sorted(g.carrier_class.unique()),
            }
        g = g[g.carrier_class == m]
    if marine_only:
        g = g[g.marine == 1]
    g = g.sort_values("priority", ascending=False).head(max(1, min(int(limit or 8), 15)))
    return _clean(
        dict(
            note="carrier x comparator cells (main comparators). papers=0 means never compared in this dataset. Interval widths differ little, so priority is driven by paper count.",
            cells=[
                dict(
                    carrier=r.carrier_class,
                    comparator=r.comparator_type,
                    papers=int(r.n_papers_cc),
                    rows=int(r.n_rows_cc),
                    interval_width_ln=r.width,
                )
                for r in g.itertuples()
            ],
        )
    )


def search_papers(query, k=4, carrier=None):
    """Full-text passage search (TF-IDF) over the source papers."""
    try:
        import rag

        hits = rag.retrieve(str(query), k=max(1, min(int(k or 4), 6)))
    except FileNotFoundError:
        return {"error": "paper index not built; run `python rag.py build` (needs papers/)"}
    except Exception as e:
        return {"error": f"paper search unavailable: {type(e).__name__}"}
    return _clean(
        dict(
            passages=[
                dict(chunk_id=c, pmcid=p, text=re.sub(r"\s+", " ", t)[:500], score=s) for c, p, t, s in hits
            ],
            note="Passages are raw paper text (TF-IDF retrieval). Quote them; do not add outside knowledge.",
        )
    )


def model_performance():
    """Held-out error vs the mean baseline, interval coverage, between-paper variance share and publication-bias summary."""
    abl = pd.read_csv(R / "ablation.csv")
    mx = json.loads((R / "mixed_effects.json").read_text())
    cov = (R / "coverage.txt").read_text()
    m = pd.read_csv(R / "mondrian.csv")
    return _clean(
        dict(
            held_out_rmse=[
                dict(model=r.model, rmse=r.grouped_rmse, r2=r.grouped_r2) for r in abl.itertuples()
            ],
            verdict="No model beats predicting the training mean on compounds it has not seen (R2 negative for all).",
            interval_coverage_text=cov.strip(),
            icc_between_paper_share=mx["icc"],
            icc_ci95=[mx["icc_lo"], mx["icc_hi"]],
            icc_after_fixed_effects=mx["icc_adj"],
            fixed_effects_share_of_variance=mx["fixed_r2"],
            publication_bias="RER > 1 in 90.8% of rows and 91% of papers; small-study slope +0.68, CI [-0.72, 2.35] (no detectable asymmetry).",
            coverage_by_skin_model=[
                dict(
                    group=r.group, rows=int(r.n), shared_calibration=r.cov_global, within_group=r.cov_mondrian
                )
                for r in m[(m.by == "skin_model")].itertuples()
            ],
        )
    )


REGISTRY = {
    f.__name__: f
    for f in (
        dataset_overview,
        summarize,
        list_rows,
        get_row,
        predict_interval,
        compare_groups,
        evidence_gaps,
        search_papers,
        model_performance,
    )
}

_FILT = {
    "carrier": "Carrier class, e.g. chitosan, NLC, nanoemulsion, liposome, ethosome, transfersome, niosome, PLGA, SLN, other",
    "comparator": "gel, solution, plain_cream, free_drug_suspension, ointment, conventional_other",
    "skin_model": "rat, porcine_ear, human_cadaver, mouse, other",
    "drug": "drug name substring",
    "marine": "true = marine-polysaccharide carriers (chitosan, alginate, carrageenan, fucoidan)",
}


def _props(*keys):
    """JSON-schema properties for the shared filter arguments."""
    return {
        k: ({"type": "boolean"} if k == "marine" else {"type": "string"}) | {"description": _FILT[k]}
        for k in keys
    }


SCHEMAS = [
    dict(
        name="dataset_overview",
        description="Size and composition of the dataset (rows, papers, molecules, carriers, comparators, skin models) and the definition of RER.",
        parameters={"type": "object", "properties": {}},
    ),
    dict(
        name="summarize",
        description="Summary statistics for rows matching filters: n rows/papers, mean ln RER with paper-bootstrap CI, geometric-mean RER, share of RER above 1; optional breakdown.",
        parameters={
            "type": "object",
            "properties": _props("carrier", "comparator", "skin_model", "drug", "marine")
            | {"group_by": {"type": "string", "description": "carrier | comparator | skin_model"}},
        },
    ),
    dict(
        name="list_rows",
        description="List individual comparisons (with PMCID, numbers, units, RER and printed +/- values) matching filters.",
        parameters={
            "type": "object",
            "properties": _props("carrier", "comparator", "skin_model", "drug", "marine")
            | {
                "pmcid": {"type": "string"},
                "sort_by": {"type": "string", "description": "rer_desc | rer_asc | pmcid"},
                "limit": {"type": "integer"},
            },
        },
    ),
    dict(
        name="get_row",
        description="Full detail for one comparison: verbatim evidence quote, +/- values and error label, formulation properties, retrieved explanation.",
        parameters={"type": "object", "properties": {"row_id": {"type": "integer"}}, "required": ["row_id"]},
    ),
    dict(
        name="predict_interval",
        description="Model centre and 80% conformal interval for RER for a carrier / comparator / skin model, plus how much data supports that combination (flags never-observed combinations).",
        parameters={
            "type": "object",
            "properties": _props("carrier", "comparator", "skin_model"),
            "required": ["carrier", "comparator", "skin_model"],
        },
    ),
    dict(
        name="compare_groups",
        description="Difference in mean ln RER between group A and group B with a paper-bootstrap 95% CI and a 'distinguishable' flag. Prefix a_/b_ filters.",
        parameters={
            "type": "object",
            "properties": {
                f"{p}_{k}": ({"type": "boolean"} if k == "marine" else {"type": "string"})
                for p in "ab"
                for k in ("carrier", "marine", "comparator", "skin_model")
            },
        },
    ),
    dict(
        name="evidence_gaps",
        description="Carrier x comparator cells with the least evidence (paper counts, interval widths).",
        parameters={
            "type": "object",
            "properties": {
                "carrier": {"type": "string"},
                "marine_only": {"type": "boolean"},
                "limit": {"type": "integer"},
            },
        },
    ),
    dict(
        name="search_papers",
        description="Search the full text of the source papers for passages (mechanisms, methods). Returns quotable passages with chunk ids and PMCIDs.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
            "required": ["query"],
        },
    ),
    dict(
        name="model_performance",
        description="How well the model performs: held-out RMSE vs the mean baseline, interval coverage, between-paper variance share (ICC), publication-bias check.",
        parameters={"type": "object", "properties": {}},
    ),
]
OPENAI_TOOLS = [{"type": "function", "function": s} for s in SCHEMAS]


def call(name, args):
    """Run a tool by name with arguments; errors come back as {'error': ...} for the model to read."""
    if name not in REGISTRY:
        return {"error": f"unknown tool {name}", "tools": sorted(REGISTRY)}
    try:
        return REGISTRY[name](**{k: v for k, v in (args or {}).items()})
    except TypeError as e:
        return {"error": f"bad arguments: {e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
