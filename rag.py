"""Grounded explanation layer (RAG) over the paper corpus.

    export ANTHROPIC_API_KEY=$(cat ~/.anthropic_key)
    python rag.py build            # chunk + index all papers -> results/rag_index.pkl   (free, local)
    python rag.py explain          # one Haiku explanation per (paper, drug) -> out/rag_explanations.json
    python rag.py ask "why do chitosan nanoparticles retain more drug in skin?"   # ad-hoc question

Design:
  * Retrieval is TF-IDF (word 1-2grams) over ~900-char passages of the full paper text (tables and
    figure captions included). No embedding API, so it is free, offline and reproducible.
  * explain: for each dataset row we retrieve 4 passages from the SAME paper (why this result happened)
    and 2 passages from OTHER papers with the same carrier class (context, labelled as such).
  * The model must answer ONLY from the passages and support every claim with a verbatim quote.
    Each quote is then checked against the passage text deterministically (same check as extraction);
    claims that fail are dropped, and if none survive the row gets no explanation (never an ungrounded one).
  * Spend goes through the shared ledger/cap in extract.py (Haiku 5.5, a few tenths of a dollar total).
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import json
import pickle
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

PAPERS = Path("papers")
IDX = Path("results/rag_index.pkl")
OUT = Path("out/rag_explanations.json")
MODEL = "claude-haiku-5-5"
CHUNK = 900


def chunk_paper(text):
    """Split a paper's text into ~CHUNK-character passages on paragraph boundaries."""
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        if len(cur) + len(p) > CHUNK and len(cur) >= 250:
            out.append(cur)
            cur = ""
        while len(p) > CHUNK * 1.6:  # very long paragraph/table: hard split on sentence-ish edges
            cut = p.rfind(". ", 0, CHUNK) + 1 or CHUNK
            out.append((cur + " " + p[:cut]).strip())
            cur = ""
            p = p[cut:].strip()
        cur = (cur + " " + p).strip()
    if cur:
        out.append(cur)
    return [c for c in out if len(c) >= 200]


def build():
    """Chunk every paper in papers/ and fit the TF-IDF index -> results/rag_index.pkl (local, free)."""
    from extract import paper_text

    recs = []
    for x in tqdm(sorted(PAPERS.glob("PMC*.xml")), desc="chunking"):
        try:
            for i, c in enumerate(chunk_paper(paper_text(x))):
                recs.append((x.stem, f"{x.stem}#{i}", c))
        except Exception as e:
            print("skip", x.name, e)
    vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english", max_features=400_000
    )
    X = vec.fit_transform([r[2] for r in recs])
    IDX.parent.mkdir(exist_ok=True)
    pickle.dump(dict(recs=recs, vec=vec, X=X), open(IDX, "wb"))
    print(f"{len(recs)} passages from {len({r[0] for r in recs})} papers -> {IDX}")


_cache = {}


def _load():
    """Load the pickled index once and cache it."""
    if not _cache:
        _cache.update(pickle.load(open(IDX, "rb")))
        _cache["pm"] = pd.Series([r[0] for r in _cache["recs"]])
    return _cache


def retrieve(query, k=4, pmcid=None, exclude_pmcid=None, exclude_text=None):
    """Top-k passages by TF-IDF cosine to the query, optionally restricted to (or excluding) a paper; returns (chunk_id, pmcid, text, score)."""
    d = _load()
    sims = (d["X"] @ d["vec"].transform([query]).T).toarray().ravel()
    idx = sims.argsort()[::-1]
    out = []
    for i in idx:
        if sims[i] <= 0:
            break
        p, cid, txt = d["recs"][i]
        if pmcid and p != pmcid:
            continue
        if exclude_pmcid and p == exclude_pmcid:
            continue
        if exclude_text and exclude_text.lower() in txt.lower():
            continue
        out.append((cid, p, txt, float(sims[i])))
        if len(out) == k:
            break
    return out


class Claim(BaseModel):
    chunk_id: str
    quote: str  # verbatim from that passage


class Explanation(BaseModel):
    """Grounded explanation."""

    explanation: str = ""  # 2-3 sentences, <=70 words, only what the passages support
    claims: list[Claim] = []
    answerable: bool = False  # false if the passages do not say why


SYSTEM = """You explain, for a pharmaceutics reader, why a nanocarrier formulation did or did not retain more drug in skin than a conventional vehicle, using ONLY the numbered passages provided.
Rules:
- Passages tagged [SAME PAPER] come from the study that produced the result; [OTHER PAPER] passages are context from different studies and must be described as such ("other studies report...").
- Every sentence in `explanation` must be supported by a verbatim quote (<= 40 words, copied exactly, no edits) listed in `claims` with its chunk_id.
- Do not use outside knowledge. Do not restate the number unless a passage states it. If the passages do not explain the mechanism, set answerable=false and give a one-sentence explanation saying the paper does not state a mechanism.
- Hedge as the authors do ("the authors attribute this to...")."""


def _row_prompt(r, same, other):
    """Prompt for explaining one dataset row from numbered same-paper and other-paper passages."""
    head = (
        f"Result: {r.drug_clean} in {r.carrier_class} ({r.carrier_material}) vs {r.comparator_type}; "
        f"skin retention ratio = {r.rer:.2f}x."
    )
    parts = [head, ""]
    for cid, _, txt, _ in same:
        parts.append(f"[{cid}] [SAME PAPER] {txt}\n")
    for cid, _, txt, _ in other:
        parts.append(f"[{cid}] [OTHER PAPER] {txt}\n")
    return "\n".join(parts)


def explain_row(r):
    """One grounded explanation for a dataset row; every claim's quote is verified against the passages, and ungrounded answers are dropped."""
    from extract import _norm

    q = f"{r.drug_clean} {r.carrier_material} {r.carrier_class} skin retention deposition enhanced higher than {r.comparator_type} mechanism because"
    same = retrieve(q, k=4, pmcid=r.pmcid)
    other = retrieve(
        f"{r.carrier_class} {r.carrier_material} skin retention mechanism",
        k=2,
        exclude_pmcid=r.pmcid,
        exclude_text=str(r.drug_clean),
    )
    if not same:
        return None
    ex = _call(MODEL, SYSTEM, _row_prompt(r, same, other), Explanation, "Explanation", 3000)
    texts = {cid: _norm(t) for cid, _, t, _ in same + other}
    ok = [
        c
        for c in ex.claims
        if c.chunk_id in texts
        and all(_norm(f) in texts[c.chunk_id] for f in re.split(r"\[\.\.\.\]|…", c.quote) if f.strip())
    ]
    if not ok and ex.answerable:
        return None  # claimed an answer but nothing verified -> drop, never ship ungrounded
    return dict(
        explanation=ex.explanation,
        answerable=ex.answerable,
        claims=[c.model_dump() for c in ok],
        dropped_claims=len(ex.claims) - len(ok),
        sources=[dict(chunk_id=cid, pmcid=p, same_paper=(p == r.pmcid)) for cid, p, _, _ in same + other],
    )


def explain_all(workers=6):
    """Explain every dataset row in a thread pool (resumable, within the spend cap) -> out/rag_explanations.json."""
    ds = pd.read_csv("dataset.csv")
    key = lambda r: f"{r.pmcid}|{r.drug_clean}|{r.carrier_class}"
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = {}
    for r in ds.itertuples():
        k = key(r)
        if k not in done and k not in todo:
            todo[k] = r
    print(f"{len(todo)} to explain ({len(done)} cached)")
    from extract import BudgetExceeded

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(explain_row, r): k for k, r in todo.items()}
        for f in tqdm(as_completed(futs), total=len(futs)):
            k = futs[f]
            try:
                done[k] = f.result()
            except BudgetExceeded as e:
                print("budget stop:", e)
                break
            except Exception as e:
                print("fail", k, str(e)[:120])
            if len(done) % 25 == 0:
                OUT.write_text(json.dumps(done))
    OUT.write_text(json.dumps(done))
    n_ok = sum(1 for v in done.values() if v and v["claims"])
    print(
        f"{len(done)} rows processed, {n_ok} with verified claims, "
        f"{sum(1 for v in done.values() if v is None)} withheld (ungrounded/no passages)"
    )


class Answer(BaseModel):
    """Grounded answer."""

    answer: str = ""
    claims: list[Claim] = []


def _call(*a, field="explanation"):
    """Call the model through extract._tool_call, retrying when it returns an empty tool call."""
    from extract import _tool_call

    for _ in range(3):  # Haiku sometimes returns an empty tool call; retry
        r = _tool_call(*a)
        if getattr(r, field):
            return r
    raise RuntimeError("empty response after 3 tries")


def ask(question):
    """Ad-hoc grounded question over the whole corpus (prints the answer and its verified quotes)."""
    from extract import _norm

    hits = retrieve(question, k=6)
    ctx = "\n".join(f"[{c}] {t}\n" for c, _, t, _ in hits)
    a = _call(
        MODEL,
        SYSTEM.split("Rules:")[0]
        + "Rules: answer ONLY from the passages, every sentence backed by a verbatim quote in claims; if they do not answer, say so.",
        f"Question: {question}\n\n{ctx}",
        Answer,
        "Answer",
        3000,
        field="answer",
    )
    texts = {c: _norm(t) for c, _, t, _ in hits}
    print(a.answer)
    for c in a.claims:
        v = c.chunk_id in texts and all(
            _norm(f) in texts[c.chunk_id] for f in re.split(r"\[\.\.\.\]|…", c.quote) if f.strip()
        )
        print(f"  {'OK ' if v else 'BAD'} {c.chunk_id}: {c.quote[:110]}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"build": build, "explain": explain_all}.get(cmd, lambda: ask(" ".join(sys.argv[2:])))()
