"""Corpus expansion with cheap abstract screening.

    python3 expand_corpus.py search            # PubMed -> out/candidates.csv (abstracts)
    python3 expand_corpus.py screen            # Haiku 5.5 on each abstract -> out/screen.csv
    python3 expand_corpus.py fetch --n 250     # top-N screened papers -> papers/*.xml + manifest

Then run extract.py as before (it resumes and only processes new papers).
Screening spend goes through the same ledger / cap as extract.py (BUDGET_USD).
Relaxed queries: the retention words are NOT required in title/abstract, because many papers
report skin retention only in the results.
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import argparse
import csv
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

import pandas as pd
import requests
from pydantic import BaseModel
from tqdm import tqdm

API_KEY = os.environ.get("NCBI_API_KEY", "")
DELAY = 0.12 if API_KEY else 0.4
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
OUT = Path("out")
SKIN = (
    "(skin[tiab] OR dermal[tiab] OR topical[tiab] OR transdermal[tiab] OR epidermis[tiab] OR cutaneous[tiab])"
)
QUERIES = {
    "marine": (
        "(chitosan[tiab] OR alginate[tiab] OR carrageenan[tiab] OR fucoidan[tiab]) AND "
        "(nanoparticle*[tiab] OR nanocarrier*[tiab] OR nanogel*[tiab] OR nanoemulsion*[tiab] OR "
        "nanocapsule*[tiab] OR nanosphere*[tiab] OR nanofiber*[tiab] OR liposom*[tiab] OR "
        "nanosystem*[tiab] OR nanoformulation*[tiab]) AND " + SKIN
    ),
    "comparison": (
        "(liposom*[tiab] OR niosom*[tiab] OR ethosom*[tiab] OR transfersom*[tiab] OR "
        '"solid lipid nanoparticle*"[tiab] OR "nanostructured lipid carrier*"[tiab] OR '
        'nanoemulsion*[tiab] OR PLGA[tiab] OR nanocarrier*[tiab] OR "lipid nanoparticle*"[tiab]) '
        "AND " + SKIN + " AND (retention[tiab] OR deposition[tiab] OR accumulation[tiab] OR "
        '"skin layers"[tiab] OR "tape stripping"[tiab] OR "ex vivo"[tiab] OR "Franz"[tiab])'
    ),
}
OA = ' AND "free full text"[Filter]'


def _get(endpoint, params, post=False):
    """GET (or POST) an NCBI E-utilities endpoint with the project tool tag; back off and retry on HTTP 429."""
    p = {"tool": "retention-corpus", **params}
    if API_KEY:
        p["api_key"] = API_KEY
    for attempt in range(6):
        r = (requests.post if post else requests.get)(
            f"{BASE}/{endpoint}", **({"data": p} if post else {"params": p}), timeout=90
        )
        if r.status_code == 429:
            time.sleep(2**attempt)
            continue
        r.raise_for_status()
        time.sleep(DELAY)
        return r
    raise RuntimeError("NCBI rate limit")


# ------------------------------------------------------------------ search
def cmd_search(args):
    """`search`: run the PubMed queries for each stratum and append new candidates (pmid, pmcid, title, abstract) to out/candidates.csv."""
    OUT.mkdir(exist_ok=True)
    seen = (
        set(pd.read_csv(OUT / "candidates.csv").pmid.astype(str))
        if (OUT / "candidates.csv").exists()
        else set()
    )
    have_pmc = {p.stem for p in Path("papers").glob("PMC*.xml")}
    rows = []
    for stratum, q in QUERIES.items():
        js = _get(
            "esearch.fcgi", {"db": "pubmed", "term": q + OA, "retmax": args.retmax, "retmode": "json"}
        ).json()["esearchresult"]
        ids = [i for i in js["idlist"] if i not in seen]
        print(f"[{stratum}] {js['count']} PubMed hits; fetching abstracts for {len(ids)} new")
        for i in tqdm(range(0, len(ids), 200)):
            root = ET.fromstring(
                _get(
                    "efetch.fcgi",
                    {"db": "pubmed", "id": ",".join(ids[i : i + 200]), "retmode": "xml"},
                    post=True,
                ).text
            )
            for art in root.iter("PubmedArticle"):
                pmid = art.findtext(".//PMID")
                pmc = next((a.text for a in art.iter("ArticleId") if a.get("IdType") == "pmc"), None)
                ab = " ".join("".join(x.itertext()) for x in art.iter("AbstractText"))
                title = (
                    "".join(art.find(".//ArticleTitle").itertext())
                    if art.find(".//ArticleTitle") is not None
                    else ""
                )
                if not pmc or not ab or pmc in have_pmc:
                    continue
                rows.append({"pmid": pmid, "pmcid": pmc, "stratum": stratum, "title": title, "abstract": ab})
    new = pd.DataFrame(rows).drop_duplicates("pmcid")
    old = pd.read_csv(OUT / "candidates.csv") if (OUT / "candidates.csv").exists() else pd.DataFrame()
    pd.concat([old, new]).drop_duplicates("pmcid").to_csv(OUT / "candidates.csv", index=False)
    print(f"new candidates (not already downloaded, with PMCID + abstract): {len(new)}")


# ------------------------------------------------------------------ screen (Haiku)
class Screen(BaseModel):
    """Triage of one paper from its title and abstract."""

    reports_skin_retention_vs_conventional: Literal["yes", "maybe", "no"]
    carrier: Literal["marine_polysaccharide", "other_nanocarrier", "none"]
    reason: str = ""


SCREEN_SYSTEM = """You triage papers for a dataset of topical drug delivery. From the title and abstract only, decide
whether the full paper likely reports QUANTITATIVE skin retention of a drug (amount or % of drug recovered IN skin,
epidermis, dermis or skin layers, e.g. tape stripping, skin extraction) for a nanocarrier formulation AND for a
matched CONVENTIONAL comparator (plain cream, gel, ointment, solution or free-drug suspension) in the same study.
yes = abstract says so; maybe = plausible (ex vivo/in vitro skin permeation/deposition study with a control formulation);
no = no skin retention/deposition work, in-vivo-only efficacy, wound dressings, or no conventional control.
carrier = marine_polysaccharide if the nanocarrier is made with chitosan, alginate, carrageenan or fucoidan;
other_nanocarrier for any other nanocarrier; none if no nanocarrier. Respond ONLY by calling the tool."""


def cmd_screen(args):
    """`screen`: have a small model judge each candidate abstract and append the decisions to out/screen.csv, inside the shared spend cap."""
    import extract as ex  # reuses the spend ledger, cap and usage log

    c = pd.read_csv(OUT / "candidates.csv")
    done = set(pd.read_csv(OUT / "screen.csv").pmcid) if (OUT / "screen.csv").exists() else set()
    todo = c[~c.pmcid.isin(done)]
    print(f"{len(todo)} abstracts to screen with {args.model}")
    lock = __import__("threading").Lock()

    def one(r):
        """Screen one candidate abstract with the model."""
        s = ex._tool_call(
            args.model,
            SCREEN_SYSTEM,
            f"TITLE: {r.title}\n\nABSTRACT: {r.abstract[:4000]}",
            Screen,
            "triage",
            400,
        )
        row = {
            "pmcid": r.pmcid,
            "pmid": r.pmid,
            "stratum": r.stratum,
            "title": r.title,
            "yes_maybe_no": s.reports_skin_retention_vs_conventional,
            "carrier": s.carrier,
            "reason": s.reason,
        }
        with lock:
            new = not (OUT / "screen.csv").exists()
            with open(OUT / "screen.csv", "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                new and w.writeheader()
                w.writerow(row)

    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(one, r) for r in todo.itertuples()]
        for f in tqdm(as_completed(futs), total=len(futs)):
            try:
                f.result()
            except ex.BudgetExceeded as e:
                print("STOPPED:", e)
                break
            except Exception as e:
                tqdm.write(f"screen error: {type(e).__name__}: {str(e)[:100]}")
    s = pd.read_csv(OUT / "screen.csv")
    print(s.groupby(["carrier", "yes_maybe_no"]).size().unstack(fill_value=0))


# ------------------------------------------------------------------ fetch
def cmd_fetch(args):
    """`fetch`: download full text for the top-ranked screened candidates (marine first) into papers/ and extend corpus_manifest.csv."""
    s = pd.read_csv(OUT / "screen.csv")
    s["rank"] = s.yes_maybe_no.map({"yes": 0, "maybe": 1, "no": 9})
    s["marine"] = (s.carrier == "marine_polysaccharide").astype(int)
    pick = (
        s[(s["rank"] < 9) & (s.carrier != "none")]
        .sort_values(["marine", "rank"], ascending=[False, True])
        .head(args.n)
    )
    print(f"selected {len(pick)}: {pick.marine.sum()} marine; {pick.yes_maybe_no.value_counts().to_dict()}")
    mf = Path("corpus_manifest.csv")
    rows = list(csv.DictReader(open(mf))) if mf.exists() else []
    have = {p.stem for p in Path("papers").glob("PMC*.xml")}
    for r in tqdm(pick.itertuples(), total=len(pick)):
        if r.pmcid in have:
            continue
        try:
            xml = _get("efetch.fcgi", {"db": "pmc", "id": r.pmcid.replace("PMC", ""), "retmode": "xml"}).text
        except Exception as e:
            tqdm.write(f"{r.pmcid}: fetch failed ({type(e).__name__})")
            continue
        if "<body" not in xml:
            tqdm.write(f"{r.pmcid}: no <body>, skipped")
            continue
        Path("papers", f"{r.pmcid}.xml").write_text(xml, encoding="utf-8")
        rows.append(
            {
                "pmcid": r.pmcid,
                "stratum": "marine" if r.marine else "comparison",
                "title": r.title,
                "bytes": len(xml),
            }
        )
    with open(mf, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pmcid", "stratum", "title", "bytes"])
        w.writeheader()
        w.writerows(rows)
    print("papers on disk:", len(list(Path("papers").glob("PMC*.xml"))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("search")
    a.add_argument("--retmax", type=int, default=3000)
    a.set_defaults(f=cmd_search)
    b = sub.add_parser("screen")
    b.add_argument("--model", default="claude-haiku-5-5")
    b.add_argument("--workers", type=int, default=8)
    b.set_defaults(f=cmd_screen)
    c = sub.add_parser("fetch")
    c.add_argument("--n", type=int, default=250)
    c.set_defaults(f=cmd_fetch)
    args = ap.parse_args()
    args.f(args)
