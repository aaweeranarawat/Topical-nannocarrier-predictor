"""± (replicate-error) values for retention comparisons, parsed from the verbatim evidence quote.

For each row: the printed ± next to the nanocarrier value and next to the comparator value (sd_nano, sd_comp).
Per paper (read from the full text on disk): whether errors are labelled SD or SEM (err_type) and the most
common replicate count n (n_rep). These are paper-level guesses, flagged as such:
    err_type  SD | SEM | mixed | unstated      (counts of 'SD' / 'SEM' / standard deviation / standard error in the text)
    n_rep     mode of 'n = k' (k in 2..12), or 'triplicate'/'three ...' -> 3; NaN if none found
se_ln_rer is only filled when err_type is SD or SEM and (for SD) n_rep is known:
    SE(mean) = SD/sqrt(n) for SD, = SD for SEM;  delta method:  se_ln_rer = sqrt((se_n/ret_n)^2 + (se_c/ret_c)^2)
relerr_ln_rer is the same delta method on the printed ± taken at face value (a noise proxy, always filled when both ± exist).
Fold-change-only rows have no ± to parse.  Nothing here calls an API.
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import re
from collections import Counter
from pathlib import Path

import numpy as np

NUM = r"(\d+(?:\.\d+)?)"
PM = re.compile(NUM + r"\s*%?\s*(?:±|\+/-|\+-)\s*" + NUM)


def parse_pm(quote, value):
    """SD printed right after `value` in the quote ('value ± err'), else NaN."""
    if not isinstance(quote, str) or not np.isfinite(value):
        return np.nan
    q = quote.replace("−", "-")
    for m in PM.finditer(q):
        if abs(float(m.group(1)) - value) <= 1e-9 * max(1.0, abs(value)):
            return float(m.group(2))
    return np.nan


_SD = re.compile(r"\bS\.?\s?D\.?\b|standard deviation", re.I)
_SEM = re.compile(r"\bS\.?\s?E\.?\s?M\.?\b|standard error", re.I)
_N = re.compile(r"\bn\s*=\s*(\d{1,2})\b", re.I)
_WORDS = {
    "triplicate": 3,
    "three independent": 3,
    "three replicates": 3,
    "three times": 3,
    "duplicate": 2,
    "four independent": 4,
    "five independent": 5,
    "six independent": 6,
}


def paper_stats(xml_path):
    """Paper-level error label (SD / SEM / mixed / unstated) and most common replicate count, guessed from the full text."""
    try:
        import xml.etree.ElementTree as ET

        text = re.sub(r"\s+", " ", " ".join(ET.parse(xml_path).getroot().itertext()))
    except Exception:
        return dict(err_type="unstated", n_rep=np.nan)
    sd = len(re.findall(r"\bS\.?D\.?\b", text)) + len(re.findall(r"standard deviation", text, flags=re.I))
    sem = len(re.findall(r"\bS\.?E\.?M\.?\b|\bSE\b", text)) + len(
        re.findall(r"standard error", text, flags=re.I)
    )
    err = "mixed" if sd and sem else "SD" if sd else "SEM" if sem else "unstated"
    ns = [int(k) for k in _N.findall(text) if 2 <= int(k) <= 12]
    low = text.lower()
    ns += [v for w, v in _WORDS.items() for _ in range(low.count(w))]
    n = Counter(ns).most_common(1)[0][0] if ns else np.nan
    return dict(err_type=err, n_rep=n)


def add_error_columns(df, papers_dir="papers"):
    """Add sd_nano, sd_comp, err_type, n_rep, relerr_ln_rer and se_ln_rer to the dataset frame."""
    df = df.copy()
    nonfold = df.retention_unit != "fold_change_only"
    df["sd_nano"] = [
        parse_pm(q, v) if nf else np.nan
        for q, v, nf in zip(df.evidence_quote, df.retention_nanocarrier, nonfold)
    ]
    df["sd_comp"] = [
        parse_pm(q, v) if nf else np.nan
        for q, v, nf in zip(df.evidence_quote, df.retention_comparator, nonfold)
    ]
    ps = {p: paper_stats(Path(papers_dir) / f"{p}.xml") for p in df.pmcid.unique()}
    df["err_type"] = df.pmcid.map(lambda p: ps[p]["err_type"])
    df["n_rep"] = df.pmcid.map(lambda p: ps[p]["n_rep"])
    both = df.sd_nano.notna() & df.sd_comp.notna()
    rel = np.sqrt((df.sd_nano / df.retention_nanocarrier) ** 2 + (df.sd_comp / df.retention_comparator) ** 2)
    df["relerr_ln_rer"] = rel.where(both)
    k = np.where(df.err_type == "SD", np.sqrt(df.n_rep), np.where(df.err_type == "SEM", 1.0, np.nan))
    se = np.sqrt(
        (df.sd_nano / k / df.retention_nanocarrier) ** 2 + (df.sd_comp / k / df.retention_comparator) ** 2
    )
    df["se_ln_rer"] = se.where(both & np.isfinite(k))
    return df
