"""papers -> extractor -> judge -> append to CSV.

    python3 extract.py --papers papers/ --out out/ [--limit 5] [--workers 6]

Appends per paper (never accumulates in memory) and is resumable: papers already listed
in out/processed.txt are skipped. Rejections (with reasons) go to out/rejected_rows.csv.
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import argparse
import csv
import json
import os
import re
import threading
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
from tqdm import tqdm

from schema import Extraction, RetentionRecord, Verdict

EXTRACT_MODEL = os.environ.get("EXTRACT_MODEL", "claude-sonnet-5-5")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-sonnet-5-5")
MAX_PAPER_CHARS = 350_000

EXTRACTOR_PROMPT = """You are extracting skin-retention data from a pharmaceutics paper.

Return one record for EACH nanocarrier-vs-comparator retention comparison
reported in the paper. If the paper reports no skin retention measurement
against a conventional vehicle, return an empty list.

HARD RULES
1. Only extract comparisons where the comparator is a CONVENTIONAL VEHICLE
   (plain cream, gel, ointment, solution, free drug suspension).
   If the only comparison is nanocarrier vs another nanocarrier, skip it.
2. Both values must come from the same experiment: same drug, same dose,
   same skin model, same assay, same timepoint.
3. evidence_quote must be copied VERBATIM from the paper and must contain
   both numbers. Never paraphrase. Never reconstruct from memory.
   If the two values sit in different rows or sentences, quote each piece separately and join
   the pieces with " [...] " - never merge non-adjacent text into one string. Every piece must be
   copied exactly as it appears. For a table, ALWAYS include the column-header row (as its own piece)
   so units and which column is which arm are visible, plus each data row used.
4. If a value is not reported, return null. Never estimate, never infer,
   never carry a number over from a different experiment.
   Every Optional field must be returned as null, never omitted and never guessed.
   drug_smiles is null unless the paper itself prints a SMILES string.
5. Retention means drug recovered FROM the skin (epidermis/dermis/skin layers/tissue
   content). Do not confuse it with cumulative permeation through the skin into the
   receptor fluid, or with encapsulation efficiency, or with release from the vehicle.
6. FOLD-CHANGE-ONLY: if the paper states retention only as a ratio versus a conventional
   vehicle (e.g. "2.85-fold higher than the drug solution") and gives no raw values, extract it with
   retention_unit="fold_change_only", retention_nanocarrier = the fold value (2.85),
   retention_comparator = 1.0, and the sentence as evidence_quote. The fold must be relative to a
   CONVENTIONAL vehicle, never relative to another nanocarrier (rule 1). "x% increase" -> fold = 1 + x/100.
7. If both values are only available as a bar chart / figure with no stated numbers
   in the text or tables, return nothing for that comparison. Do not read values off a figure.

Paper text follows."""

JUDGE_PROMPT = """You are verifying one extracted record against the quote it came from.

You will be given:
  - the evidence_quote (pieces of text from the paper joined by "[...]"; each piece was
    already machine-verified as verbatim)
  - the extracted field values

Check ONLY these, mechanically:
  a. Does retention_nanocarrier appear in the quote?
  b. Does retention_comparator appear in the quote? (EXCEPTION: if retention_unit is
     fold_change_only, retention_comparator must be 1.0 and the quote must state the
     nanocarrier value as a fold/ratio/percent-increase relative to a conventional vehicle,
     not relative to another nanocarrier.)
  c. Do the units in the quote match retention_unit?
  d. Is the number assigned to the nanocarrier actually the nanocarrier's
     value in the quote, and not the comparator's?
  e. Does the timepoint in the record match the quote, if the quote states one?

Reject if any check fails. Do not be generous. Do not reason about whether
the number is plausible — only whether the quote supports it.
Give a one-sentence reason; when rejecting, start the reason with the failed check letter, e.g. "d: ..."."""


# ---------------------------------------------------------------- JATS -> text
def _txt(el):
    """Whitespace-normalised text of an XML element."""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _table_text(tw):
    """Flatten a JATS table (label, caption, header and rows) into pipe-separated text so each number keeps its column context."""
    lines = []
    label = tw.find("label")
    cap = tw.find("caption")
    head = " ".join(
        x for x in (_txt(label) if label is not None else "", _txt(cap) if cap is not None else "") if x
    )
    lines.append(f"[TABLE] {head}")
    for tr in tw.iter("tr"):
        cells = [_txt(c) for c in tr if c.tag in ("td", "th")]
        if any(cells):
            lines.append(" | ".join(cells))
    foot = tw.find(".//table-wrap-foot")
    if foot is not None:
        lines.append("[TABLE NOTE] " + _txt(foot))
    return "\n".join(lines)


def paper_text(xml_path):
    """Plain text of a PMC XML article (title, abstract, body sections, tables, figure captions): the text the extractor reads and the quote check searches."""
    root = ET.parse(xml_path).getroot()
    out = []
    t = root.find(".//article-title")
    if t is not None:
        out.append("TITLE: " + _txt(t))
    ab = root.find(".//abstract")
    if ab is not None:
        out.append("ABSTRACT: " + _txt(ab))
    body = root.find(".//body")
    if body is None:
        return "\n\n".join(out)

    def walk(node):
        """Recursively collect paragraph, table and caption text from a body node."""
        for ch in node:
            if ch.tag == "sec":
                title = ch.find("title")
                if title is not None:
                    out.append("## " + _txt(title))
                walk(ch)
            elif ch.tag == "p":
                out.append(_txt(ch))
                for tw in ch.iter("table-wrap"):  # tables embedded in paragraphs
                    out.append(_table_text(tw))
            elif ch.tag == "table-wrap":
                out.append(_table_text(ch))
            elif ch.tag == "fig":
                cap = ch.find("caption")
                lab = ch.find("label")
                out.append(
                    "[FIGURE] "
                    + " ".join(
                        x
                        for x in (_txt(lab) if lab is not None else "", _txt(cap) if cap is not None else "")
                        if x
                    )
                )

    walk(body)
    in_body = {id(x) for x in body.iter("table-wrap")} | {id(x) for x in body.iter("fig")}
    for tw in root.iter("table-wrap"):  # PMC often puts these in <floats-group>
        if id(tw) not in in_body:
            out.append(_table_text(tw))
    for fg in root.iter("fig"):
        if id(fg) not in in_body:
            cap, lab = fg.find("caption"), fg.find("label")
            out.append(
                "[FIGURE] "
                + " ".join(
                    x
                    for x in (_txt(lab) if lab is not None else "", _txt(cap) if cap is not None else "")
                    if x
                )
            )
    return "\n\n".join(out)[:MAX_PAPER_CHARS]


# ---------------------------------------------------------------- deterministic checks
def _norm(s):
    """Normalise text for the verbatim check: NFKC, micro signs to 'u', dash variants to '-', collapse whitespace, lower-case."""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("µ", "u").replace("μ", "u")
    s = re.sub(r"[‐‑‒–—−]", "-", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_is_verbatim(quote, text_norm):
    """Every fragment (pieces joined by [...]) must appear verbatim in the paper."""
    frags = [f.strip() for f in re.split(r"\[\.\.\.\]|…", quote) if f.strip()]
    return bool(frags) and all(_norm(f) in text_norm for f in frags)


def numbers_in(s):
    """All numbers appearing in a string (commas removed), as floats."""
    return [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", _norm(s).replace(",", ""))]


def value_in_quote(v, quote):
    """True if the quote contains a number equal to v within 0.1%."""
    return any(abs(n - v) <= max(1e-9, 1e-3 * abs(v)) for n in numbers_in(quote))


def precheck(rec, text_norm):
    """Cheap mechanical gates before the LLM judge. Returns a reject reason or None."""
    if not quote_is_verbatim(rec.evidence_quote, text_norm):
        return "pre: evidence_quote is not verbatim from the paper"
    if rec.retention_unit == "fold_change_only":
        if rec.retention_comparator != 1.0:
            return "pre: fold_change_only requires retention_comparator == 1.0"
        if not value_in_quote(rec.retention_nanocarrier, rec.evidence_quote) and not value_in_quote(
            (rec.retention_nanocarrier - 1) * 100, rec.evidence_quote
        ):
            return "pre: fold value not found in quote"
    else:
        if not value_in_quote(rec.retention_nanocarrier, rec.evidence_quote):
            return "pre: retention_nanocarrier value not found in quote"
        if not value_in_quote(rec.retention_comparator, rec.evidence_quote):
            return "pre: retention_comparator value not found in quote"
    return None


# ---------------------------------------------------------------- spend ledger + cap
# $ per million tokens (input, output, cache-read), from the Claude API model table.
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
BUDGET_USD = float(os.environ.get("BUDGET_USD", "50"))
STOP_MARGIN = 1.0  # stop this far under the cap so in-flight calls cannot overshoot it
LEDGER = Path("out/spend.json")
USAGE_LOG = Path("out/usage.csv")
# Spend made before the ledger existed (est. ~2.6M extractor input tokens + judge, rounded UP).
PRIOR_SPEND_ESTIMATE = 12.0
_spend_lock = threading.Lock()
_stop = threading.Event()


class BudgetExceeded(RuntimeError):
    pass


def _ledger_total():
    """Total USD spent so far: the ledger file, or the seeded pre-ledger estimate if it does not exist yet."""
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())["total_usd"]
    return PRIOR_SPEND_ESTIMATE


def record_usage(model, usage, tag):
    """Price one API response from its token usage, add it to the spend ledger under a lock, and log it with a tag."""
    pin, pout, pcache = PRICES[model]
    inp = usage.input_tokens or 0
    out = usage.output_tokens or 0
    cr = getattr(usage, "cache_read_input_tokens", 0) or 0
    cost = (inp * pin + out * pout + cr * pcache) / 1e6
    with _spend_lock:
        total = _ledger_total() + cost
        LEDGER.parent.mkdir(exist_ok=True)
        LEDGER.write_text(
            json.dumps(
                {
                    "total_usd": round(total, 4),
                    "cap_usd": BUDGET_USD,
                    "prior_estimate_usd": PRIOR_SPEND_ESTIMATE,
                }
            )
        )
        new = not USAGE_LOG.exists()
        with open(USAGE_LOG, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(
                    [
                        "model",
                        "tag",
                        "input_tokens",
                        "output_tokens",
                        "cache_read",
                        "cost_usd",
                        "running_total_usd",
                    ]
                )
            w.writerow([model, tag, inp, out, cr, round(cost, 5), round(total, 4)])
        if total >= BUDGET_USD - STOP_MARGIN:
            _stop.set()


def check_budget():
    """Raise BudgetExceeded once the ledger reaches the cap minus a safety margin (and stop other worker threads)."""
    if _stop.is_set() or _ledger_total() >= BUDGET_USD - STOP_MARGIN:
        _stop.set()
        raise BudgetExceeded(f"spend ledger at ${_ledger_total():.2f} of ${BUDGET_USD:.0f} cap")


# ---------------------------------------------------------------- LLM calls
client = anthropic.Anthropic()


def _tool_call(model, system, user, model_cls, name, max_tokens):
    """Call a model with one tool and return the tool input validated as `model_cls`. Checks the budget first and records spend."""
    check_budget()
    schema = model_cls.model_json_schema()
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user + f"\n\nRespond ONLY by calling the {name} tool."}],
        tools=[{"name": name, "description": model_cls.__doc__ or name, "input_schema": schema}],
        tool_choice={"type": "auto"},  # forced tool_choice is rejected by this model
    )
    try:  # temperature 0 via extra_body: this SDK version has no temperature kwarg
        resp = client.messages.create(extra_body={"temperature": 0}, **kwargs)
    except anthropic.BadRequestError as e:
        if "temperature" not in str(e).lower():
            raise
        resp = client.messages.create(**kwargs)  # model does not accept temperature
    record_usage(model, resp.usage, name)
    for block in resp.content:
        if block.type == "tool_use":
            return model_cls.model_validate(block.input)
    raise RuntimeError("no tool_use block returned")


def extract_paper(text):
    """Extract every qualifying retention comparison from one paper's text."""
    return _tool_call(EXTRACT_MODEL, EXTRACTOR_PROMPT, text, Extraction, "record_extractions", 16000).records


def judge_record(rec: RetentionRecord):
    """Ask the judge model to check one extracted record against its evidence quote; returns a Verdict (accept/reject + reason)."""
    fields = {
        "retention_nanocarrier": rec.retention_nanocarrier,
        "retention_comparator": rec.retention_comparator,
        "retention_unit": rec.retention_unit,
        "comparator_type": rec.comparator_type,
        "carrier_material": rec.carrier_material,
        "timepoint_h": rec.timepoint_h,
        "drug_name": rec.drug_name,
    }
    user = f"evidence_quote:\n{rec.evidence_quote}\n\nextracted fields:\n{json.dumps(fields, indent=2)}"
    return _tool_call(JUDGE_MODEL, JUDGE_PROMPT, user, Verdict, "give_verdict", 600)


# ---------------------------------------------------------------- driver
REC_COLS = list(RetentionRecord.model_fields)
ACC_COLS = ["pmcid", "stratum"] + REC_COLS + ["judge_reason"]
REJ_COLS = ["pmcid", "stage", "reason"] + REC_COLS
lock = threading.Lock()


def append_rows(path, cols, rows):
    """Append rows to a CSV (writing the header if the file is new), under a lock so worker threads do not interleave."""
    with lock:
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(rows)


def process(xml_path, stratum, out):
    """Extract one paper: run the deterministic pre-check, then the judge, write accepted and rejected rows, and mark the paper processed."""
    pmcid = xml_path.stem
    text = paper_text(xml_path)
    text_norm = _norm(text)
    recs = extract_paper(text)
    acc, rej = [], []
    for r in recs:
        d = r.model_dump()
        reason = precheck(r, text_norm)
        if reason:
            rej.append({"pmcid": pmcid, "stage": "precheck", "reason": reason, **d})
            continue
        v = judge_record(r)
        if v.verdict == "accept":
            acc.append({"pmcid": pmcid, "stratum": stratum, **d, "judge_reason": v.reason})
        else:
            rej.append({"pmcid": pmcid, "stage": "judge", "reason": v.reason, **d})
    # one write per paper, then mark processed (so a crash mid-paper just redoes that paper)
    if acc:
        append_rows(out / "extracted_rows.csv", ACC_COLS, acc)
    if rej:
        append_rows(out / "rejected_rows.csv", REJ_COLS, rej)
    with lock, open(out / "processed.txt", "a") as f:
        f.write(f"{pmcid}\t{len(recs)}\t{len(acc)}\t{len(rej)}\n")
    return pmcid, len(recs), len(acc), len(rej)


def main():
    """CLI: extract all unprocessed papers in a thread pool (resumable; stops cleanly at the spend cap)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", default="papers/")
    ap.add_argument("--out", default="out/")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*", help="specific PMCIDs")
    args = ap.parse_args()

    papers, out = Path(args.papers), Path(args.out)
    out.mkdir(exist_ok=True)
    strata = {}
    mf = Path("corpus_manifest.csv")
    if mf.exists():
        strata = {r["pmcid"]: r["stratum"] for r in csv.DictReader(open(mf))}
    done = set()
    if (out / "processed.txt").exists():
        done = {line.split("\t")[0] for line in open(out / "processed.txt")}
    todo = sorted(p for p in papers.glob("PMC*.xml") if p.stem not in done)
    if args.only:
        todo = [p for p in todo if p.stem in set(args.only)]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} papers to process ({len(done)} already done)")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process, p, strata.get(p.stem, "unknown"), out): p for p in todo}
        for fut in tqdm(as_completed(futs), total=len(futs)):
            p = futs[fut]
            try:
                pmcid, n, a, r = fut.result()
                tqdm.write(f"{pmcid}: {n} extracted, {a} accepted, {r} rejected")
            except BudgetExceeded as e:
                _stop.set()
                tqdm.write(f"STOPPED: {e}. Remaining papers left unprocessed (resume later).")
            except Exception as e:
                tqdm.write(f"{p.stem}: FAILED ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
