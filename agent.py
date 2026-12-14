"""'Ask the dataset': a tool-calling agent on a LOCAL model (LM Studio, OpenAI-compatible API). No API spend.

    lms server start && lms load qwen/qwen3.6-35b-a3b --context-length 16384 -y
    python agent.py "How well does chitosan retain drug compared with a solution?"

The model never sees the dataset directly. It must call tools (tools.py) that compute from dataset.csv and results/.
After it answers, verify() checks the answer against the tool outputs: every cited PMCID must have been returned by a tool,
and every non-trivial number must match a tool-returned number (or a simple transform: x100, exp). Anything else is flagged
as unverified. Same idea as the extraction quote check: the checker is deterministic code, not another model.
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import json
import math
import os
import re
import sys
import time

import requests

import tools as T

BASE = os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1")
MODEL = os.environ.get("LLM_MODEL", "qwen/qwen3.6-35b-a3b")
MAX_STEPS = 8

SYSTEM = """You are a research assistant for one dataset: retention of drug in skin with a nanocarrier versus a conventional vehicle (gel, solution, cream, suspension), extracted from open-access papers.
Key terms: RER = retention with the nanocarrier / retention with the comparator (1 = no benefit). ln RER is its natural log. 'Papers' are the independent units; several rows from one paper are correlated.

How to work:
- Answer ONLY from tool results. Never use outside knowledge for numbers, and never invent a PMCID, drug, or value. Call tools before answering any question about the data; if no tool can answer, say so.
- Quote numbers exactly as the tools return them (RER in x form, e.g. 2.6x; ln RER where asked). Always say how many rows and papers support a claim, and cite papers as [PMC1234567].
- If a tool returns an error with valid_values, retry once with a valid value.
- predict_interval gives an 80% interval and the support behind it. If support says NEVER OBSERVED, say plainly that the data has no such comparison and the interval is an extrapolation. The model centre is not better than the dataset average; lead with the interval and the evidence counts.
- For group comparisons use compare_groups and report whether the CI excludes 0. If it includes 0, say the groups are not distinguishable; do not describe a difference as real.
- If a question is not about this dataset (general knowledge, trivia, other topics), reply in one sentence that it is outside what this tool covers and do not answer it.
- Do not give clinical, regulatory, or formulation-design advice. You may describe what the data shows and where it is thin.
- Be brief: 1-2 sentence answer first, then the supporting evidence as a short list, then at most two caveats. No filler."""

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
_PMC = re.compile(r"PMC\d+")
# text that looks like a number but is not a data claim: row references, years, definitional 80%/95% levels
_NON_CLAIMS = [
    re.compile(r"PMC\d+(#\d+)?"),
    re.compile(r"\b(row|rows|row_id|id)\s*#?\s*\d+", re.I),
    re.compile(r"\b(19|20)\d\d\b"),
    re.compile(r"\b(80|95)\s*%\s*(\w+[- ]){0,2}(interval|CI|confidence|coverage|range|band)", re.I),
]


def _numbers(text):
    """All numeric tokens in `text`, as floats."""
    return [float(m.group()) for m in _NUM.finditer(text)]


def _allowed_values(trace_text):
    """Numbers an answer may legitimately quote: every number a tool returned, plus simple transforms of it
    (x100 for shares, exp() for ln -> fold, 1/x, |x|, and complements such as within-paper share = 1 - ICC)."""
    pool = set()
    for y in _numbers(_PMC.sub(" ", trace_text)):
        pool.update({y, y * 100, abs(y), 1 - y, (1 - y) * 100})
        if abs(y) < 12:
            pool.add(math.exp(y))
        if 1e-9 < abs(y) < 50:
            pool.add(1 / y)
    return pool


def _supported(x, decimals, pool):
    """True if x matches some allowed value within rounding (as many decimals as x was written with) or 1.1%."""
    tol = max(0.011 * abs(x), 0.51 * 10 ** (-decimals))
    return any(abs(x - y) <= max(tol, 0.011 * abs(y)) for y in pool)


def verify(answer, trace, question=""):
    """Deterministic check of an answer against the tool results it was built from.

    Returns dict(ok, unknown_pmcids, unverified_numbers). A cited PMCID is unknown unless a tool returned it or
    the user typed it in the question; a number is unverified unless it matches a tool-returned value (see
    _allowed_values). Small whole numbers (counts, list numbering) are ignored.
    """
    blob = " ".join(json.dumps(t["result"]) for t in trace)
    seen = set(_PMC.findall(blob)) | set(_PMC.findall(question))
    cited = set(_PMC.findall(answer))
    pool = _allowed_values(blob)
    text = answer
    for pattern in _NON_CLAIMS:
        text = pattern.sub(" ", text)
    bad = []
    for m in _NUM.finditer(text):
        token = m.group()
        x = float(token)
        if abs(x) <= 12 and "." not in token:
            continue
        decimals = len(token.split(".")[1]) if "." in token else 0
        if not _supported(x, decimals, pool):
            bad.append(token)
    unknown = sorted(cited - seen)
    return dict(ok=not unknown and not bad, unknown_pmcids=unknown, unverified_numbers=sorted(set(bad)))


def _clip(o, n=6500):
    """JSON-encode a tool result, truncated so it fits the model's context."""
    s = json.dumps(o)
    return s if len(s) <= n else s[:n] + '..."truncated"}'


def ask(question, history=None, base=BASE, model=MODEL, timeout=300, on_step=None):
    """Run the tool-calling loop (at most MAX_STEPS rounds) and return dict(answer, trace, verification, seconds, steps, model).

    `history` is prior user/assistant turns; `on_step(trace_item)` is called after each tool call.
    """
    msgs = [{"role": "system", "content": SYSTEM}] + (history or []) + [{"role": "user", "content": question}]
    trace, t0, seen = [], time.time(), set()
    for step in range(MAX_STEPS):
        r = requests.post(
            f"{base}/chat/completions",
            timeout=timeout,
            json=dict(model=model, messages=msgs, tools=T.OPENAI_TOOLS, temperature=0.2, max_tokens=2500),
        )
        r.raise_for_status()
        m = r.json()["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        if not calls:
            ans = re.sub(r"<think>.*?</think>", "", m.get("content") or "", flags=re.S).strip()
            return dict(
                answer=ans,
                trace=trace,
                verification=verify(ans, trace, question),
                seconds=round(time.time() - t0, 1),
                steps=step + 1,
                model=model,
            )
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        for c in calls:
            name = c["function"]["name"]
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except Exception:
                args = {}
            key = (name, json.dumps(args, sort_keys=True))
            res = (
                T.call(name, args) if key not in seen else {"note": "duplicate call; use the earlier result"}
            )
            seen.add(key)
            trace.append(dict(tool=name, args=args, result=res))
            if on_step:
                on_step(trace[-1])
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": _clip(res)})
    ans = "I could not finish within the tool-call limit. Partial evidence is in the trace."
    return dict(
        answer=ans,
        trace=trace,
        verification=verify(ans, trace, question),
        seconds=round(time.time() - t0, 1),
        steps=MAX_STEPS,
        model=model,
    )


def available(base=BASE):
    """True if the OpenAI-compatible server (LM Studio) answers /models."""
    try:
        return requests.get(f"{base}/models", timeout=2).ok
    except Exception:
        return False


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How many papers are in the dataset and which carriers are most common?"
    out = ask(q, on_step=lambda s: print(f"  tool: {s['tool']}({json.dumps(s['args'])})"))
    print(
        "\n"
        + out["answer"]
        + f"\n\n[{out['seconds']}s, {out['steps']} steps, verification: {out['verification']}]"
    )
