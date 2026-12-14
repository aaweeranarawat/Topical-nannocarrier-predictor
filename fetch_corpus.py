"""Pull open-access JATS XML from PubMed Central.

Marine polysaccharide carriers are deliberately oversampled (declared design choice,
see BUILD.md). Queries enumerate polymer names; the bare word 'marine' is never used
(it maps to MeSH 'military personnel').

    python3 fetch_corpus.py --marine 5 --comparison 5     # smoke test
    python3 fetch_corpus.py                                # marine 50, comparison 70
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import argparse
import csv
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

EMAIL = os.environ.get("NCBI_EMAIL", "")  # optional; set NCBI_EMAIL to identify yourself
API_KEY = os.environ.get("NCBI_API_KEY", "")
DELAY = 0.12 if API_KEY else 0.4  # 10 req/s with key, 3 req/s without
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ROOT = Path(__file__).parent
PAPERS = ROOT / "papers"
MANIFEST = ROOT / "corpus_manifest.csv"

SKIN = "(skin[Title/Abstract] OR dermal[Title/Abstract] OR topical[Title/Abstract] OR transdermal[Title/Abstract] OR epidermis[Title/Abstract])"
RETENTION = '(retention[Title/Abstract] OR deposition[Title/Abstract] OR "skin accumulation"[Title/Abstract] OR "drug accumulation"[Title/Abstract] OR "tape stripping"[Title/Abstract] OR "Franz diffusion"[Title/Abstract] OR permeation[Title/Abstract])'
OA = "open access[filter]"

QUERIES = {
    "marine": (
        "(chitosan[Title/Abstract] OR alginate[Title/Abstract] OR carrageenan[Title/Abstract] "
        "OR fucoidan[Title/Abstract]) AND (nanoparticle*[Title/Abstract] OR nanocarrier*[Title/Abstract] "
        "OR nanogel*[Title/Abstract] OR nanoemulsion*[Title/Abstract] OR nanocapsule*[Title/Abstract] "
        "OR nanofiber*[Title/Abstract]) AND " + SKIN + " AND " + RETENTION + " AND " + OA
    ),
    "comparison": (
        "(liposome*[Title/Abstract] OR niosome*[Title/Abstract] OR ethosome*[Title/Abstract] "
        'OR transfersome*[Title/Abstract] OR "solid lipid nanoparticle*"[Title/Abstract] '
        'OR "nanostructured lipid carrier*"[Title/Abstract] OR nanoemulsion*[Title/Abstract] '
        "OR PLGA[Title/Abstract]) AND " + SKIN + " AND " + RETENTION + " AND "
        "(cream[Title/Abstract] OR gel[Title/Abstract] OR ointment[Title/Abstract] "
        'OR "drug solution"[Title/Abstract] OR "free drug"[Title/Abstract] OR suspension[Title/Abstract] '
        "OR conventional[Title/Abstract]) AND " + OA
    ),
}


def _params(extra):
    """Query parameters for NCBI E-utilities: tool name, contact email and API key if set, plus the call's own."""
    p = {"tool": "retention-corpus"}
    if EMAIL:
        p["email"] = EMAIL
    if API_KEY:
        p["api_key"] = API_KEY
    p.update(extra)
    return p


def _get(endpoint, params, retries=5):
    """GET an E-utilities endpoint, backing off and retrying on HTTP 429."""
    for attempt in range(retries):
        r = requests.get(f"{BASE}/{endpoint}", params=_params(params), timeout=60)
        if r.status_code == 429:
            time.sleep(2**attempt)
            continue
        r.raise_for_status()
        time.sleep(DELAY)
        return r
    raise RuntimeError(f"gave up on {endpoint} after {retries} tries (HTTP 429)")


def search(term, retmax):
    """PMC search: returns (list of PMC ids, total hit count)."""
    r = _get(
        "esearch.fcgi", {"db": "pmc", "term": term, "retmax": retmax, "retmode": "json", "sort": "relevance"}
    )
    js = r.json()["esearchresult"]
    return js["idlist"], int(js["count"])


def fetch_xml(pmc_numeric_id):
    """Download one article's full-text XML."""
    return _get("efetch.fcgi", {"db": "pmc", "id": pmc_numeric_id, "retmode": "xml"}).text


def has_body(xml_text):
    """True if the XML has a full-text body (some PMC records are abstract-only)."""
    return "<body" in xml_text


def title_of(xml_text):
    """Article title from the XML, or '' if it cannot be parsed."""
    try:
        root = ET.fromstring(xml_text)
        t = root.find(".//article-title")
        return "".join(t.itertext()).strip() if t is not None else ""
    except ET.ParseError:
        return ""


def main():
    """CLI: fetch marine-carrier and comparison papers into papers/ and write corpus_manifest.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--marine", type=int, default=50)
    ap.add_argument("--comparison", type=int, default=70)
    args = ap.parse_args()
    PAPERS.mkdir(exist_ok=True)

    have = {p.stem for p in PAPERS.glob("PMC*.xml")}
    rows = []
    if MANIFEST.exists():
        rows = list(csv.DictReader(open(MANIFEST)))
    seen = {r["pmcid"] for r in rows} | have

    for stratum, target in (("marine", args.marine), ("comparison", args.comparison)):
        have_n = sum(1 for r in rows if r["stratum"] == stratum)
        ids, count = search(QUERIES[stratum], retmax=max(target * 4, 50))
        print(f"[{stratum}] {count} PMC hits; need {target}, already have {have_n}")
        for pid in ids:
            if have_n >= target:
                break
            pmcid = f"PMC{pid}"
            if pmcid in seen:
                continue
            seen.add(pmcid)
            try:
                xml = fetch_xml(pid)
            except Exception as e:  # network blip: skip, keep going
                print(f"  {pmcid}: fetch failed ({e})")
                continue
            if not has_body(xml):
                print(f"  {pmcid}: no <body> (not in OA subset), skipped")
                continue
            (PAPERS / f"{pmcid}.xml").write_text(xml, encoding="utf-8")
            rows.append({"pmcid": pmcid, "stratum": stratum, "title": title_of(xml), "bytes": len(xml)})
            have_n += 1
            print(f"  {pmcid}: saved ({have_n}/{target})")

    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pmcid", "stratum", "title", "bytes"])
        w.writeheader()
        w.writerows(rows)
    print(f"manifest: {len(rows)} papers -> {MANIFEST.name}")


if __name__ == "__main__":
    main()
