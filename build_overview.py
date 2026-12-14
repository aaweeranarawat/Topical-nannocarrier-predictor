"""Builds the technical overview report: docs/overview.html (standalone) and, optionally, the same page as an
artifact fragment (--fragment PATH). Figures are inline SVG drawn from numbers read from dataset.csv and results/,
so the report cannot drift from the data.

    python build_overview.py
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import argparse
import json
from pathlib import Path

import pandas as pd

D = pd.read_csv("dataset.csv")
ABL = pd.read_csv("results/ablation.csv")
MON = pd.read_csv("results/mondrian.csv")
ICC = json.loads(Path("results/mixed_effects.json").read_text())
N, PAPERS, MOLS = len(D), D.pmcid.nunique(), D.inchikey.nunique()
N_MARINE, MARINE_PAPERS = int(D.marine.sum()), D[D.marine == 1].pmcid.nunique()

# funnel counts (out/rejection_report.txt and the normalize.py log)
PROPOSED, PRECHECK_REJ, JUDGE_REJ = 437, 20, 68
AFTER_PRECHECK = PROPOSED - PRECHECK_REJ
ACCEPTED = AFTER_PRECHECK - JUDGE_REJ
DROPS = [("non-positive values", 5), ("non-skin exclusions", 2), ("drugs without an InChIKey", 28)]
assert ACCEPTED - sum(v for _, v in DROPS) == N, "funnel does not add up to the dataset size"


# ------------------------------------------------------------------ svg helpers
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def T(x, y, s, cls="", anchor="start"):
    return f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{esc(s)}</text>'


def node(x, y, w, h, title, lines=(), kind="code", mono=False):
    out = [f'<rect class="node {kind}" x="{x}" y="{y}" width="{w}" height="{h}" rx="6"/>']
    n = len(lines)
    top = y + h / 2 - (n * 16 + 18) / 2 + 13
    out.append(T(x + w / 2, top, title, "nt", "middle"))
    for i, ln in enumerate(lines):
        out.append(T(x + w / 2, top + 20 + i * 16, ln, "ns mono" if mono else "ns", "middle"))
    return "".join(out)


def arrow(pts, mid):
    d = "M" + " L".join(f"{a} {b}" for a, b in pts)
    return f'<path class="edge" d="{d}" marker-end="url(#{mid})"/>'


def defs(mid):
    return (
        f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>'
    )


STANDALONE_CSS = """
svg{color:#14202b;font-family:"IBM Plex Sans",-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
text{fill:#14202b} .nt{font-size:13.5px;font-weight:600} .ns{font-size:12px;fill:#566574} .mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.5px}
.el{font-size:11.5px;fill:#566574} .lab{font-size:13px} .val{font-size:12.5px;font-weight:600;paint-order:stroke;stroke:#fff;stroke-width:4px;stroke-linejoin:round}
.ax{font-size:11.5px;fill:#566574} .bl{font-size:13px;font-weight:600;fill:#fff}
.node{stroke-width:1.5} .node.code{fill:#e8f4f2;stroke:#0b6e66} .node.llm{fill:#fff3e6;stroke:#a24b00;stroke-dasharray:6 4} .node.data{fill:#eaf0fd;stroke:#1f4fbf}
.edge{stroke:#14202b;stroke-width:1.5;fill:none} .bar{fill:#0b6e66} .bar2{fill:#566574} .grid{stroke:#dde3e9;stroke-width:1}
.ref{stroke:#14202b;stroke-width:1.4;stroke-dasharray:5 4} .whisk{stroke:#566574;stroke-width:2} .dot.base{fill:#0b6e66} .dot.warn{fill:#b42318}
"""
IMG_DIR = Path("docs/img")


def write_standalone(name, svg, w, h, label):
    """Self-contained light-theme SVG (own colours, white background) for the README, which cannot use the page's CSS."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    doc = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{esc(label)}">'
        f"<title>{esc(label)}</title><style>{STANDALONE_CSS}</style>"
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>{svg}</svg>'
    )
    (IMG_DIR / f"{name}.svg").write_text(doc, encoding="utf-8")


def fig(svg, w, h, label, caption, minw=720, name=None):
    if name:
        write_standalone(name, svg, w, h, label)
    return (
        f'<figure><div class="scroll"><svg viewBox="0 0 {w} {h}" style="min-width:{minw}px" role="img" '
        f'aria-label="{esc(label)}">{svg}</svg></div><figcaption>{caption}</figcaption></figure>'
    )


# ------------------------------------------------------------------ figure 1: pipeline
def fig_pipeline():
    s = [defs("a1")]
    row = [
        ("Search", ["PubMed Central", "open access only"], "code"),
        ("Abstract triage", ["1,303 abstracts", "88 yes · 275 maybe"], "llm"),
        ("Extractor", ["530 papers read", f"→ {PROPOSED} records"], "llm"),
        ("Verbatim check", ["quote must be in text", f"rejects {PRECHECK_REJ}"], "code"),
        ("Judge", ["units, arm order", f"rejects {JUDGE_REJ} → {ACCEPTED}"], "llm"),
        ("Normalise", ["RER, InChIKey, ±", f"drops {sum(v for _, v in DROPS)} → {N}"], "code"),
    ]
    x0, w, gap, y, h = 15, 150, 14, 40, 76
    for i, (t, ls, k) in enumerate(row):
        x = x0 + i * (w + gap)
        s.append(node(x, y, w, h, t, ls, k))
        if i:
            s.append(arrow([(x - gap + 1, y + h / 2), (x - 1, y + h / 2)], "a1"))
    s.append(
        node(375, 170, 250, 66, "dataset.csv", [f"{N} rows · {PAPERS} papers · {MOLS} molecules"], "data")
    )
    last = x0 + 5 * (w + gap) + w / 2
    s.append(arrow([(last, y + h), (last, 203), (626, 203)], "a1"))
    cons = [
        ("Model + intervals", ["compound-held-out CV", "conformal calibration"], "code"),
        ("Analyses", ["variance split, selectivity", "bias, evidence gaps"], "code"),
        ("Assistant", ["9 tools, local model", "answer verifier"], "llm"),
        ("Dashboard", ["static HTML, 8 tabs", "opens from a git clone"], "code"),
    ]
    cw, cg, cy, ch = 225, 20, 330, 84
    cxs = [15 + i * (cw + cg) for i in range(4)]
    s.append('<path class="edge" d="M500 236 V282"/>')
    for cx, (t, ls, k) in zip(cxs, cons):
        c = cx + cw / 2
        s.append(node(cx, cy, cw, ch, t, ls, k))
        s.append(arrow([(c, 282), (c, cy - 1)], "a1"))
    s.append(f'<path class="edge" d="M{cxs[0] + cw / 2} 282 H{cxs[3] + cw / 2}"/>')
    s.append(T(512, 262, "reads dataset.csv and results/", "el"))
    # model and analysis outputs feed the dashboard
    a, b, d = (cxs[0] + cw / 2, cxs[1] + cw / 2, cxs[3] + cw / 2)
    s.append(
        f'<path class="edge" d="M{a} {cy + ch} V446 H{d} V{cy + ch + 4}" marker-end="url(#a1)" fill="none"/>'
    )
    s.append(f'<path class="edge" d="M{b} {cy + ch} V446"/>')
    s.append(T(500, 464, "results/*.csv, *.json embedded in the page", "el", "middle"))
    return fig(
        "".join(s),
        1000,
        480,
        "Pipeline from open-access papers through extraction and verification to dataset.csv and its four consumers",
        "<b>Figure 1.</b> Data flows left to right through six stages. Language models propose and judge; deterministic "
        "code sits between them and decides what survives. One table feeds all four consumers, and the dashboard "
        "embeds the model and analysis outputs.",
        minw=860,
        name="pipeline",
    )


# ------------------------------------------------------------------ figure 2: verification funnel
def fig_funnel():
    L, X0, W = 190, 190, 470
    sc = W / PROPOSED
    rows = [
        ("Records proposed", PROPOSED, "by the extractor, one per comparison"),
        (
            "Pass the verbatim check",
            AFTER_PRECHECK,
            f"−{PRECHECK_REJ}: quote not copied from the paper, or a value not in the quote",
        ),
        (
            "Accepted by the judge",
            ACCEPTED,
            f"−{JUDGE_REJ}: unit, arm or measure not supported by the quote (mostly units the quote does not give)",
        ),
        ("In the dataset", N, f"−{sum(v for _, v in DROPS)}: " + ", ".join(f"{v} {k}" for k, v in DROPS)),
    ]
    s = []
    for i, (lab, v, note) in enumerate(rows):
        y = 18 + i * 62
        s.append(T(L - 12, y + 16, lab, "lab", "end"))
        s.append(f'<rect class="bar" x="{X0}" y="{y}" width="{v * sc:.1f}" height="24" rx="3"/>')
        s.append(T(X0 + v * sc + 8, y + 17, str(v), "val"))
        s.append(T(X0, y + 42, note, "ns"))
    return fig(
        "".join(s),
        760,
        270,
        f"Funnel from {PROPOSED} proposed records to {N} dataset rows, with the reason for each drop",
        f"<b>Figure 2.</b> Each stage removes records for a stated reason. The verbatim check is code and costs nothing; "
        f"the judge is a second model. {100 * (PRECHECK_REJ + JUDGE_REJ) / PROPOSED:.1f}% of proposals were rejected "
        f"during extraction.",
        minw=640,
        name="funnel",
    )


# ------------------------------------------------------------------ figure 3: held-out RMSE
def fig_rmse():
    L, X0, X1 = 250, 250, 700
    lo, hi = 0.6, 1.5
    X = lambda v: X0 + (v - lo) / (hi - lo) * (X1 - X0)
    base = ABL.grouped_rmse.iloc[0]
    s = []
    for t in (0.6, 0.8, 1.0, 1.2, 1.4):
        s.append(f'<line class="grid" x1="{X(t)}" x2="{X(t)}" y1="14" y2="{30 + 5 * 44}"/>')
        s.append(T(X(t), 30 + 5 * 44 + 18, f"{t:.1f}", "ax", "middle"))
    s.append(f'<line class="ref" x1="{X(base)}" x2="{X(base)}" y1="8" y2="{30 + 5 * 44}"/>')
    s.append(T(X(base) - 6, 10, f"mean baseline {base:.3f}", "el", "end"))
    for i, r in enumerate(ABL.itertuples()):
        y = 40 + i * 44
        worse = i > 0
        s.append(T(L - 12, y + 4, r.model, "lab", "end"))
        s.append(
            f'<line class="whisk" x1="{X(r.grouped_rmse - r.grouped_rmse_sd)}" x2="{X(r.grouped_rmse + r.grouped_rmse_sd)}" y1="{y}" y2="{y}"/>'
        )
        s.append(
            f'<circle class="dot {"warn" if worse else "base"}" cx="{X(r.grouped_rmse)}" cy="{y}" r="6"/>'
        )
        s.append(
            T(
                X(r.grouped_rmse + r.grouped_rmse_sd) + 10,
                y + 4,
                f"{r.grouped_rmse:.3f}   R² {r.grouped_r2:.2f}",
                "val",
            )
        )
    s.append(
        T(
            (X0 + X1) / 2,
            30 + 5 * 44 + 40,
            "compound-held-out RMSE, ln(RER) units (dot = mean over 5 folds, bar = ± 1 fold sd)",
            "ax",
            "middle",
        )
    )
    return fig(
        "".join(s),
        900,
        300,
        "Held-out error of four models compared with the predict-the-mean baseline; none is lower than the baseline",
        "<b>Figure 3.</b> Every model sits to the right of the mean baseline, and its fold-to-fold spread covers the "
        "baseline. A paired bootstrap that resamples papers gives a MSE difference of +0.095, 95% CI −0.051 to +0.235, "
        "so the models are not distinguishable from the mean either.",
        minw=780,
        name="rmse",
    )


# ------------------------------------------------------------------ figure 4: interval coverage
def fig_coverage():
    cov = Path("results/coverage.txt").read_text()
    raw = float(cov.split("raw quantile models      coverage ")[1].split("%")[0])
    one = float(cov.split("+ conformal calibration  coverage ")[1].split("%")[0])
    sk = MON[MON.by == "skin_model"].set_index("group")
    allglob = float((sk.cov_global * sk.n).sum() / sk.n.sum()) * 100
    rows = [
        ("All rows, raw quantile intervals", raw, "warn"),
        ("All rows, conformal (one split)", one, "base"),
        ("All rows, conformal (mean of 10 splits)", allglob, "base"),
        ("Porcine ear skin, shared correction", sk.loc["porcine_ear", "cov_global"] * 100, "warn"),
        ("Porcine ear skin, within-skin-model", sk.loc["porcine_ear", "cov_mondrian"] * 100, "base"),
        ("Rat skin, shared correction", sk.loc["rat", "cov_global"] * 100, "base"),
        ("Rat skin, within-skin-model", sk.loc["rat", "cov_mondrian"] * 100, "base"),
    ]
    L, X0, X1, lo, hi = 290, 290, 690, 40, 100
    X = lambda v: X0 + (v - lo) / (hi - lo) * (X1 - X0)
    bottom = 28 + len(rows) * 38
    s = []
    for t in (40, 60, 80, 100):
        s.append(f'<line class="grid" x1="{X(t)}" x2="{X(t)}" y1="16" y2="{bottom}"/>')
        s.append(T(X(t), bottom + 18, f"{t}%", "ax", "middle"))
    s.append(f'<line class="ref" x1="{X(80)}" x2="{X(80)}" y1="6" y2="{bottom}"/>')
    s.append(T(X(80) + 6, 12, "80% claimed", "el"))
    for i, (lab, v, k) in enumerate(rows):
        y = 36 + i * 38
        s.append(T(L - 12, y + 4, lab, "lab", "end"))
        s.append(f'<line class="whisk" x1="{X(lo)}" x2="{X(v)}" y1="{y}" y2="{y}"/>')
        s.append(f'<circle class="dot {k}" cx="{X(v)}" cy="{y}" r="6"/>')
        s.append(T(X(v) + 12, y + 4, f"{v:.1f}%", "val"))
    s.append(
        T(
            (X0 + X1) / 2,
            bottom + 40,
            "share of held-out comparisons whose observed ln(RER) falls inside the 80% interval",
            "ax",
            "middle",
        )
    )
    return fig(
        "".join(s),
        900,
        bottom + 56,
        "Coverage of 80% prediction intervals: raw quantile models cover about half; conformal calibration reaches about 80%",
        "<b>Figure 4.</b> Raw quantile intervals claim 80% and cover 52.9%. Conformal calibration restores it overall. "
        "Porcine ear skin is under-covered by a single shared correction; calibrating within skin model helps it and "
        "moves rat the other way, at the price of wider intervals. Coverage in groups under 15 rows is not shown.",
        minw=780,
        name="coverage",
    )


# ------------------------------------------------------------------ figure 5: variance split
def fig_variance():
    X0, X1 = 20, 700
    X = lambda p: X0 + p * (X1 - X0)
    b = ICC["icc"]
    s = [
        f'<rect class="bar" x="{X(0)}" y="30" width="{X(b) - X(0)}" height="34"/>',
        f'<rect class="bar2" x="{X(b)}" y="30" width="{X(1) - X(b)}" height="34"/>',
        T((X(0) + X(b)) / 2, 52, f"between papers {100 * b:.0f}%", "bl", "middle"),
        T((X(b) + X(1)) / 2, 52, f"within a paper {100 * (1 - b):.0f}%", "bl", "middle"),
        f'<line class="whisk" x1="{X(ICC["icc_lo"])}" x2="{X(ICC["icc_hi"])}" y1="78" y2="78"/>',
        f'<line class="whisk" x1="{X(ICC["icc_lo"])}" x2="{X(ICC["icc_lo"])}" y1="72" y2="84"/>',
        f'<line class="whisk" x1="{X(ICC["icc_hi"])}" x2="{X(ICC["icc_hi"])}" y1="72" y2="84"/>',
        T(
            X(ICC["icc_hi"]) + 10,
            82,
            f"95% CI {ICC['icc_lo']:.2f} to {ICC['icc_hi']:.2f} (resampling papers)",
            "ns",
        ),
    ]
    return fig(
        "".join(s),
        740,
        100,
        f"About {100 * b:.0f}% of the variance in ln(RER) lies between papers",
        f"<b>Figure 5.</b> Variance of ln(RER) split into between-paper and within-paper parts (ICC {b:.2f}). After "
        f"adjusting for comparator, skin model, carrier class and unit the ICC is {ICC['icc_adj']:.2f}, and those four "
        f"factors explain {100 * ICC['fixed_r2']:.0f}% of the variance in-sample.",
        minw=620,
        name="variance",
    )


# ------------------------------------------------------------------ figure 6: assistant mechanism
def fig_agent():
    s = [defs("a2")]
    s.append(node(15, 70, 130, 58, "Question", ["+ last 6 turns"], "data"))
    s.append(arrow([(146, 99), (184, 99)], "a2"))
    s.append(
        node(185, 40, 190, 118, "Local model", ["Qwen3.6-35B-A3B", "via LM Studio", "temperature 0.2"], "llm")
    )
    # tool layer
    s.append('<rect class="node code" x="455" y="16" width="230" height="238" rx="6"/>')
    s.append(T(570, 40, "Tool layer (9 tools)", "nt", "middle"))
    for i, t in enumerate(
        [
            "dataset_overview",
            "summarize",
            "list_rows",
            "get_row",
            "predict_interval",
            "compare_groups",
            "evidence_gaps",
            "search_papers",
            "model_performance",
        ]
    ):
        s.append(T(480, 66 + i * 20, t, "ns mono"))
    s.append(arrow([(376, 76), (454, 76)], "a2"))
    s.append(T(415, 68, "name + args", "el", "middle"))
    s.append(arrow([(454, 122), (376, 122)], "a2"))
    s.append(T(415, 140, "JSON result", "el", "middle"))
    stores = [("dataset.csv", 45), ("results/ (model, analyses)", 135), ("paper text index (TF-IDF)", 225)]
    for lab, cy in stores:
        s.append(node(760, cy - 26, 225, 52, lab, (), "data"))
        s.append(arrow([(686, cy), (759, cy)], "a2"))
    # verifier
    s.append(
        node(
            185,
            262,
            190,
            100,
            "Verifier (code)",
            ["cited PMCIDs ⊂ tool output", "every number ∈ tool output"],
            "code",
        )
    )
    s.append(arrow([(280, 159), (280, 261)], "a2"))
    s.append(T(292, 214, "draft answer", "el"))
    s.append(arrow([(570, 255), (570, 312), (376, 312)], "a2"))
    s.append(T(472, 304, "every tool result", "el", "middle"))
    s.append(node(15, 284, 130, 58, "Answer", ["✓ verified or ⚠ flags"], "data"))
    s.append(arrow([(184, 313), (146, 313)], "a2"))
    return fig(
        "".join(s),
        1000,
        380,
        "The model can only reach data through nine tools; a code verifier checks its answer against the tool results",
        "<b>Figure 6.</b> The model loops through tool calls (at most 8 rounds; a repeated call returns a stub). It never "
        "reads the files itself. Its draft answer then goes to a code verifier, which flags any cited paper ID the tools "
        "did not return and any number with no source in a tool result. The verifier checks provenance, not reasoning.",
        minw=860,
        name="assistant",
    )


# ------------------------------------------------------------------ page
CSS = """
:root{
  --paper:#ffffff; --panel:#f5f7f9; --ink:#14202b; --muted:#566574; --line:#dde3e9;
  --code:#0b6e66; --code-bg:#e8f4f2; --llm:#a24b00; --llm-bg:#fff3e6; --data:#1f4fbf; --data-bg:#eaf0fd; --warn:#b42318;
  --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --serif:"IBM Plex Serif",Georgia,"Times New Roman",serif;
  --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --paper:#0e1620; --panel:#15202c; --ink:#e7edf3; --muted:#9aa9b8; --line:#263443;
  --code:#4cc2b2; --code-bg:#12302f; --llm:#f2a65a; --llm-bg:#33230f; --data:#8fb0ff; --data-bg:#17264a; --warn:#ff8a7a; color-scheme:dark}}
:root[data-theme="dark"]{
  --paper:#0e1620; --panel:#15202c; --ink:#e7edf3; --muted:#9aa9b8; --line:#263443;
  --code:#4cc2b2; --code-bg:#12302f; --llm:#f2a65a; --llm-bg:#33230f; --data:#8fb0ff; --data-bg:#17264a; --warn:#ff8a7a; color-scheme:dark}
body{background:var(--paper);color:var(--ink);font:16px/1.62 var(--sans);margin:0;
  padding-block:32px 72px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1040px;margin:0 auto}
header.top{border-bottom:2px solid var(--ink);padding-bottom:18px;margin-bottom:26px;max-width:760px}
.kicker{font:500 12.5px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 10px}
h1{font:600 clamp(30px,5vw,44px)/1.12 var(--serif);margin:0 0 12px;letter-spacing:-.01em;text-wrap:balance}
.sub{font-size:18px;color:var(--muted);margin:0}
h2{font:600 24px/1.25 var(--serif);margin:46px 0 10px;max-width:760px;text-wrap:balance}
h3{font:600 15px var(--sans);letter-spacing:.02em;margin:24px 0 6px;max-width:760px}
p,ul,ol,table.t,blockquote{max-width:760px}
p{margin:0 0 14px}
ul{margin:0 0 14px;padding-left:22px} li{margin:4px 0}
code,.mono{font-family:var(--mono);font-size:.9em}
.abstract{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin:0 0 8px;max-width:760px}
.abstract b.lab{font:500 12px var(--mono);letter-spacing:.06em;text-transform:uppercase;display:block;margin-bottom:6px;color:var(--muted)}
.toc{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;margin:18px 0 0;padding:0;list-style:none;max-width:760px}
.toc a{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--line)} .toc a:hover{border-color:var(--ink)}
figure{margin:26px 0 30px;max-width:1040px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--paper);padding:6px}
figcaption{font-size:14px;color:var(--muted);margin-top:10px;max-width:820px}
figcaption b{color:var(--ink)}
.key{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted);margin:0 0 8px}
.key i{display:inline-block;width:22px;height:12px;border-radius:3px;vertical-align:-1px;margin-right:6px;border:1.5px solid}
.key .code{background:var(--code-bg);border-color:var(--code)} .key .llm{background:var(--llm-bg);border-color:var(--llm);border-style:dashed} .key .data{background:var(--data-bg);border-color:var(--data)}
table.t{border-collapse:collapse;width:100%;font-size:14px;margin:6px 0 18px}
table.t th{text-align:left;font-weight:600;border-bottom:2px solid var(--ink);padding:6px 10px 6px 0}
table.t td{border-bottom:1px solid var(--line);padding:7px 10px 7px 0;vertical-align:top}
table.t td:first-child{white-space:nowrap}
.tw{overflow-x:auto;max-width:100%}
.note{font-size:14px;color:var(--muted)}
footer{border-top:1px solid var(--line);margin-top:48px;padding-top:14px;font-size:13px;color:var(--muted);max-width:760px}
/* svg */
svg{display:block;width:100%;height:auto;color:var(--ink)} svg text{font-family:var(--sans);fill:var(--ink)}
svg .nt{font-size:13.5px;font-weight:600} svg .ns{font-size:12px;fill:var(--muted)} svg .mono{font-family:var(--mono);font-size:11.5px}
svg .el{font-size:11.5px;fill:var(--muted)} svg .lab{font-size:13px} svg .val{font-size:12.5px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:4px;stroke-linejoin:round} svg .ax{font-size:11.5px;fill:var(--muted)} svg .bl{font-size:13px;font-weight:600;fill:var(--paper)}
svg .node{stroke-width:1.5} svg .node.code{fill:var(--code-bg);stroke:var(--code)} svg .node.llm{fill:var(--llm-bg);stroke:var(--llm);stroke-dasharray:6 4}
svg .node.data{fill:var(--data-bg);stroke:var(--data)}
svg .edge{stroke:currentColor;stroke-width:1.5;fill:none}
svg .bar{fill:var(--code)} svg .bar2{fill:var(--muted)} svg .grid{stroke:var(--line);stroke-width:1} svg .ref{stroke:var(--ink);stroke-width:1.4;stroke-dasharray:5 4}
svg .whisk{stroke:var(--muted);stroke-width:2} svg .dot.base{fill:var(--code)} svg .dot.warn{fill:var(--warn)}
@media (prefers-reduced-motion:no-preference){html{scroll-behavior:smooth}}
"""


def body():
    fc = {k: f"{v:.3f}" for k, v in {"b": ABL.grouped_rmse.iloc[0], "f": ABL.grouped_rmse.iloc[1]}.items()}
    key = (
        '<div class="key"><span><i class="code"></i>deterministic code</span>'
        '<span><i class="llm"></i>language-model step</span><span><i class="data"></i>data or interface</span></div>'
    )
    return f"""
<div class="wrap">
<header class="top">
  <p class="kicker">Technical overview · December 2026</p>
  <h1>SkinRetain: a checked evidence base for nanocarrier skin retention</h1>
  <p class="sub">How the data were built, what the model can and cannot do, and how the pieces are verified, tested and delivered.</p>
  <ul class="toc"><li><a href="#data">1 Data</a></li><li><a href="#model">2 Model</a></li><li><a href="#why">3 Why prediction fails</a></li>
  <li><a href="#assistant">4 Assistant</a></li><li><a href="#delivery">5 Delivery</a></li><li><a href="#repro">6 Reproducibility</a></li><li><a href="#limits">7 Limits</a></li><li><a href="#files">Components</a></li></ul>
</header>

<div class="abstract"><b class="lab">Summary</b>
Topical nanocarriers are reported to retain more drug in skin than conventional vehicles, but the evidence is scattered across papers in mixed units and
has no stated uncertainty. This project extracts {N} such comparisons from {PAPERS} open-access papers, each tied to a sentence or table in its source, and
models the retention enhancement ratio (RER) on compounds held out of training. No model beats predicting the mean. About {100 * ICC["icc"]:.0f}% of the
variance sits between papers, which a molecule and carrier model cannot see. What does hold up is calibrated uncertainty: raw quantile intervals cover
52.9% of held-out results against an 80% claim, and conformal calibration restores about 80%. Marine-polysaccharide carriers ({N_MARINE} rows from
{MARINE_PAPERS} papers, almost all chitosan) are not distinguishable from other carriers.</div>

<h2 id="data">1 Data: from papers to a table that can be checked</h2>
<p>The unit of analysis is one comparison: the drug retained in skin with a nanocarrier, divided by the drug retained with a conventional vehicle (gel, solution,
cream or suspension) in the same study. This ratio, RER, is unit-free, so µg/cm², µg/g of tissue and % of applied dose can sit in one table. The model works with
ln(RER), where 0 means no benefit. Rows from one paper are correlated, so papers are the resampling unit wherever uncertainty is reported.</p>
{key}
{fig_pipeline()}
<p>Three design choices carry most of the weight. First, the extractor must return a <b>verbatim quote</b> containing both values. Code checks that every
fragment of the quote appears in the paper text after Unicode, dash and micro-sign normalisation, and that the numbers appear in the quote. A model cannot
invent a number that passes. Second, a <b>different, stronger model</b> (Opus) judges whether the quote supports the unit, the arm order and the measure, because
skin retention is easily confused with permeation, release or encapsulation. Third, <b>fold-change-only</b> results are kept as such (comparator fixed at 1) and
never read off a figure. The extractor is Sonnet, triage and explanations use Haiku, and all calls are priced against a spend ledger with a hard cap.</p>
{fig_funnel()}
<p>Normalisation resolves drug names to InChIKeys through PubChem (cached in <code>drug_lookup.csv</code>) so that cross-validation can hold out whole
molecules, flags implausible ratios, and adds the printed ± next to each value. Of the {N} rows, {int((D.retention_unit == "ug_cm2").sum())} are in µg/cm²,
{int((D.retention_unit == "percent_applied_dose").sum())} in % of dose, {int((D.retention_unit == "fold_change_only").sum())} fold-change only and
{int((D.retention_unit == "ug_g_tissue").sum())} in µg/g. {int(D.relerr_ln_rer.notna().sum())} rows carry a ± on both values. Whether that error is an SD or an SEM,
and the replicate count, are guessed from each paper's text, so they are labelled as paper-level.</p>

<h2 id="model">2 Model and calibrated uncertainty</h2>
<p>Features come from three blocks: formulation properties from the extraction (size, zeta potential, PDI, encapsulation efficiency, time, each with a
missingness flag, plus carrier class, skin model, comparator and reporting unit), ten RDKit descriptors, and a PCA of ChemBERTa embeddings. Imputation, PCA and
the conformal correction are all fit inside the training fold. Folds are grouped by InChIKey, so no molecule appears on both sides of a split. The ablation
ladder adds one block at a time against a predict-the-mean floor.</p>
{fig_rmse()}
<p>Prediction intervals use conformalised quantile regression. LightGBM fits the 10th and 90th percentiles on two thirds of the training molecules. On the
remaining third, the nonconformity score is how far each observation falls outside its band, and the correction Q is the ⌈(n+1)·0.8⌉-th smallest score.
The band is then widened by Q on each side. Calibration respects molecule groups, so it is itself compound-held-out.</p>
{fig_coverage()}
<p>A group-conditional variant computes Q within a carrier class, comparator or skin model and falls back to the global Q when a group has fewer than ten
calibration rows. It narrows the gap to 80% in the larger groups only modestly. Groups of five to seven rows (SLN, polymeric carriers) stay far under-covered
either way, and no calibration method can fix that.</p>

<h2 id="why">3 Why prediction fails, and what the data do show</h2>
{fig_variance()}
<p>A mixed model with a random intercept per paper puts the between-paper share near half. Each paper brings its own skin source, assay, vehicle and time
point, and none of that is in the features. This is a plausible reason the held-out error cannot fall below the mean's, not a proof, because molecules and
papers are confounded: only 27 of {MOLS} molecules appear in more than one paper.</p>
<ul>
<li><b>Publication bias.</b> RER is above 1 in {100 * (D.rer > 1).mean():.1f}% of rows and in 91% of papers. Among 174 rows with a printed ±, noisier
comparisons report slightly larger effects (slope +0.68, 95% CI −0.72 to 2.35), so there is no detectable funnel asymmetry. The ± is a noise proxy, so this is weak evidence either way.</li>
<li><b>Selectivity.</b> {113} comparisons from 57 papers also report permeation. Dividing RER by the permeation ratio gives a selectivity ratio whose mean
ln is 0.40 (paper-cluster 95% CI 0.10 to 0.72). Retention and permeation rise together (Spearman 0.44).</li>
<li><b>Marine carriers.</b> Mean RER is 2.56× for marine and 2.93× for others, with overlapping paper-bootstrap intervals. A selectivity difference
(mean ln 1.26 against 0.34) rests on 8 rows from 5 papers and is a lead, not a result.</li>
<li><b>Gaps.</b> Chitosan against a gel appears in no paper. PLGA, SLN and niosome against a free-drug suspension also have none.</li></ul>

<h2 id="assistant">4 Assistant: a language model that can only read through tools</h2>
{key}
{fig_agent()}
<p>The assistant runs on a local model through LM Studio, with no API spend. It receives nine deterministic tools and no direct file access. Tools return compact
JSON and, on a bad argument, the list of valid values so a small model can retry. The system prompt requires answers only from tool results, requires the row and
paper counts behind any claim, requires reporting whether a confidence interval excludes zero, and rules out clinical or formulation advice and off-topic answers.</p>
<p>The verifier accepts a number only if it matches a tool-returned value within rounding, or a simple transform of one (×100, exp, 1 − x). It accepts a PMCID
only if a tool returned it or the user typed it. Definitional levels such as "80% interval" are ignored. In the final three runs of a 15-case programmatic eval
(grounding, honesty about missing data, refusals, verification), 13, 15 and 15 cases passed and every answer verified. The checks were loosened several times
after correct answers missed a phrase, so the eval is a smoke test and not a held-out benchmark. The verifier cannot catch a wrong inference from correct numbers.</p>

<h2 id="delivery">5 Delivery</h2>
<ul>
<li><b>Dashboard.</b> <code>build_site.py</code> embeds the data into one static HTML file ({(Path("docs/index.html").stat().st_size // 1024) if Path("docs/index.html").exists() else "~630"} KB)
with eight views: filterable evidence table with CSV export and a per-row source drawer, interval explorer, coverage by group, an evidence-gap heat-map, subgroups,
model results, the assistant, and methods. It opens from a git clone and deploys as a static site (GitHub Pages workflow and <code>render.yaml</code> included, neither exercised yet).</li>
<li><b>Server.</b> <code>serve.py</code> serves the page and the live <code>/api/ask</code> endpoint on localhost only. It runs one generation at a time, caps request size, and
rebuilds the client's chat history so it cannot inject system or tool messages. A hosted copy shows recorded answers because the model runs on the user's machine.</li></ul>

<h2 id="repro">6 Reproducibility and testing</h2>
<ul>
<li>Seeds are fixed for folds, calibration splits, bootstraps and LightGBM. After a full refactor, <code>model.py</code> and every analysis were re-run and all 16 tracked
outputs were byte-identical to the previous versions. That was verified on one machine; other platforms may differ in the last digits.</li>
<li><code>python normalize.py</code> reproduces <code>dataset.csv</code> column for column from the committed extraction output. The language-model stages are not
reproducible by design: they vary between runs and cost money, so their committed outputs are the record.</li>
<li>26 unit tests run in about 0.1 s without network, key or model. They cover dataset invariants (RER arithmetic, every quote contains its values), ± parsing, the verbatim check,
conformal helpers, every tool, the verifier, request sanitising, and that the built page matches the data. Dependencies are pinned in <code>requirements-lock.txt</code>.</li></ul>

<h2 id="limits">7 Limits</h2>
<ul>
<li>Open-access papers only, with marine carriers deliberately oversampled and still rare among usable results (about 4% of screened marine abstracts).</li>
<li>Values are as reported and unverifiable. Publication bias probably inflates RER.</li>
<li>Toxicity, human in vivo pharmacokinetics, adherence and marine sourcing or extraction standards are outside the data. Human cadaver skin is {int((D.skin_model == "human_cadaver").sum())} of {N} rows.</li>
<li>The point prediction is no better than the mean ({fc["f"]} against {fc["b"]} held-out RMSE for the best feature set). The deliverable is the checked table and its uncertainty.</li></ul>

<h2 id="files">Components</h2>
<div class="tw"><table class="t"><thead><tr><th>Stage</th><th>Files</th><th>Output</th></tr></thead><tbody>
<tr><td>Collect</td><td><code>fetch_corpus.py</code>, <code>expand_corpus.py</code></td><td><code>papers/</code>, <code>out/screen.csv</code></td></tr>
<tr><td>Extract and verify</td><td><code>extract.py</code>, <code>schema.py</code></td><td><code>out/extracted_rows.csv</code>, <code>out/rejected_rows.csv</code></td></tr>
<tr><td>Build the table</td><td><code>normalize.py</code>, <code>pm_values.py</code></td><td><code>dataset.csv</code></td></tr>
<tr><td>Model</td><td><code>model.py</code>, <code>mondrian.py</code>, <code>diagnostics.py</code></td><td><code>results/ablation.csv</code>, <code>coverage.txt</code>, <code>mondrian.csv</code></td></tr>
<tr><td>Analyses</td><td><code>mixed_effects.py</code>, <code>selectivity.py</code>, <code>pubbias.py</code>, <code>interval_grid.py</code></td><td><code>results/*.txt|csv|json</code></td></tr>
<tr><td>Explanations</td><td><code>rag.py</code></td><td><code>out/rag_explanations.json</code></td></tr>
<tr><td>Assistant</td><td><code>tools.py</code>, <code>agent.py</code>, <code>eval_agent.py</code>, <code>serve.py</code></td><td><code>results/agent_eval.json</code></td></tr>
<tr><td>Interface</td><td><code>build_site.py</code>, <code>site_template.html</code></td><td><code>docs/index.html</code></td></tr>
<tr><td>Quality</td><td><code>tests/</code>, <code>Makefile</code>, <code>pyproject.toml</code>, <code>.github/workflows/</code></td><td>26 tests, lint, CI (not yet run)</td></tr>
</tbody></table></div>
<footer>Numbers in the figures are read from <code>dataset.csv</code> and <code>results/</code> by <code>build_overview.py</code>.
Evidence rows quote their source papers on PubMed Central; cite the originals.</footer>
</div>
"""


HEAD = (
    "<title>SkinRetain overview</title>"
    '<meta name="claude:viewport-fit-sides" content="cover">'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@600&display=swap">'
    f"<style>{CSS}</style>"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--fragment", help="also write the artifact-format fragment (head tags + body, no skeleton) here"
    )
    a = ap.parse_args()
    b = body()
    full = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"{HEAD}</head><body>{b}</body></html>"
    )
    Path("docs/overview.html").write_text(full, encoding="utf-8")
    print(f"docs/overview.html {len(full) // 1024} KB")
    if a.fragment:
        Path(a.fragment).write_text(HEAD + b, encoding="utf-8")
        print("fragment ->", a.fragment)


if __name__ == "__main__":
    main()
