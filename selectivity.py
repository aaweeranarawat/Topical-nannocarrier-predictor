"""Selectivity ratio SR = RER / PER, where PER = permeation_nanocarrier / permeation_comparator.
SR > 1: the carrier raises skin retention more than it raises passage through the skin.
Units cancel in each ratio as long as the paper used one unit per arm pair (permeation unit is not stored).
Read-only on dataset.csv.   python selectivity.py -> results/selectivity.{txt,csv,png}
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("dataset.csv")
n_all = len(d)
d = d.dropna(subset=["permeation_nanocarrier", "permeation_comparator"])
d = d[(d.permeation_nanocarrier > 0) & (d.permeation_comparator > 0)].copy()
d["per"] = d.permeation_nanocarrier / d.permeation_comparator
d["ln_per"] = np.log(d.per)
d["sr"] = d.rer / d.per
d["ln_sr"] = np.log(d.sr)
d.to_csv("results/selectivity.csv", index=False)

rng = np.random.default_rng(0)
L = []


def say(s=""):
    """Print a report line and keep it for results/selectivity.txt."""
    L.append(s)
    print(s)


def boot(vals, groups, f=np.mean, B=4000):
    """paper-cluster bootstrap CI"""
    idx = pd.Series(np.arange(len(vals))).groupby(groups.values).apply(list).tolist()
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(idx), len(idx))
        out.append(f(vals[np.concatenate([idx[i] for i in pick])]))
    return np.percentile(out, [2.5, 97.5])


say(
    f"SELECTIVITY RATIO  (rows with both permeation values >0: {len(d)} of {n_all}; {d.pmcid.nunique()} papers)"
)
say("  SR = RER / PER;  ln SR > 0 means retention gained more than permeation.")
ci = boot(d.ln_sr.values, d.pmcid)
say(
    f"  mean ln SR {d.ln_sr.mean():.2f}  paper-cluster 95% CI [{ci[0]:.2f}, {ci[1]:.2f}];  median SR {d.sr.median():.2f}"
)
say(
    f"  SR > 1 in {100 * (d.sr > 1).mean():.0f}% of rows;  RER > 1 in {100 * (d.rer > 1).mean():.0f}%;  PER > 1 in {100 * (d.per > 1).mean():.0f}%"
)
rho, p = stats.spearmanr(d.ln_rer, d.ln_per)
say(
    f"  Spearman(ln RER, ln PER) = {rho:.2f} (p={p:.3g}): carriers that raise retention also tend to raise permeation"
    if rho > 0
    else f"  Spearman(ln RER, ln PER) = {rho:.2f} (p={p:.3g})"
)
say("\n  by carrier class (n rows / n papers / mean ln SR / median SR):")
for c, g in d.groupby("carrier_class"):
    if len(g) >= 3:
        say(f"    {c:18s} {len(g):3d} {g.pmcid.nunique():3d}   {g.ln_sr.mean():6.2f}   {g.sr.median():5.2f}")
m, o = d[d.marine == 1], d[d.marine == 0]
say(f"\n  marine rows {len(m)} ({m.pmcid.nunique()} papers), other {len(o)} ({o.pmcid.nunique()} papers)")
if len(m) >= 3:
    say(
        f"    mean ln SR marine {m.ln_sr.mean():.2f} {np.round(boot(m.ln_sr.values, m.pmcid), 2)}  vs other {o.ln_sr.mean():.2f} {np.round(boot(o.ln_sr.values, o.pmcid), 2)}"
    )
say(
    "\n  Caveats: permeation unit/time is not stored (assumed matched within a row); permeation and retention may be at different timepoints;"
)
say(
    "  rows in a paper are correlated (CIs resample papers); fold-change-only rows use the fold for both ratios."
)
open("results/selectivity.txt", "w").write("\n".join(L))

fig, ax = plt.subplots(figsize=(5.6, 5))
for flag, col, lab in [(0, "#8aa0b8", "other"), (1, "#c0392b", "marine")]:
    g = d[d.marine == flag]
    ax.scatter(g.ln_per, g.ln_rer, s=18, c=col, alpha=0.75, label=lab)
lim = [min(d.ln_per.min(), d.ln_rer.min()) - 0.3, max(d.ln_per.max(), d.ln_rer.max()) + 0.3]
ax.plot(lim, lim, "k--", lw=1)
ax.axhline(0, c="#ccc", lw=0.8)
ax.axvline(0, c="#ccc", lw=0.8)
ax.set_xlabel("ln PER (permeation ratio)")
ax.set_ylabel("ln RER (retention ratio)")
ax.set_title("Above the diagonal: SR > 1 (retention favoured)")
ax.legend()
fig.tight_layout()
fig.savefig("results/selectivity.png", dpi=150)
