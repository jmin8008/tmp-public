"""Replay an official question list through the app's /query pipeline.

Sends every question the way a real user would — plain natural language, no
`category_slug` — so the run also exercises category detection, not just
retrieval. Each result is classified into one failure mode so runs are
comparable over time.

    python run_question_list.py --xlsx <path> --out results.json

Verdicts (first match wins, most severe first):

    CRASH     backend emitted `error`, or no answer text at all
    TIMEOUT   no response within --timeout
    NO_CAT    category not detected -> app asks the user to disambiguate
    MISROUTE  detected a DIFFERENT category than the sheet expects
    NO_CAND   right category, zero candidates
    FALLBACK  candidates found, but the evidence gate refused to commit
    OK        confident recommendation with citations
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import unicodedata
from pathlib import Path

FALLBACK_MARKERS = ("확신 추천", "찾지 못했습니다", "통과하지 못해")


def norm(s: str | None) -> str:
    """'Reservoir / Reagent Reservoir' == 'Reservoir/Reagent Reservoir'."""
    if not s:
        return ""
    return re.sub(r"[\s/()\-]+", "", unicodedata.normalize("NFKC", str(s)).casefold())


def load_questions(xlsx: Path) -> list[tuple[str, str]]:
    from openpyxl import load_workbook

    ws = load_workbook(xlsx, data_only=True).worksheets[0]
    out = []
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if not row or not row[1]:
            continue
        category = str(row[1]).strip()
        for cell in row[2:]:
            if cell and str(cell).strip():
                out.append((category, str(cell).strip()))
    return out


def ask(query: str, base_url: str, timeout: int) -> dict:
    """One SSE round-trip, reduced to the fields the verdict needs."""
    raw = subprocess.run(
        ["curl", "-sN", "--max-time", str(timeout), "-X", "POST", f"{base_url}/api/v1/query",
         "-H", "Content-Type: application/json",
         "-d", json.dumps({"query": query}, ensure_ascii=False)],
        capture_output=True, text=True,
    ).stdout

    detected, confidence, candidates, answer, citations, error = None, None, 0, "", 0, None
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        try:
            ev = json.loads(line[6:])
        except json.JSONDecodeError:
            continue
        kind = ev.get("type")
        if kind == "tool_step":
            content = ev.get("content") or ""
            m = re.search(r"카테고리 확정: (.+?) \(신뢰도 ([\d.]+)\)", content)
            if m:
                detected, confidence = m.group(1), float(m.group(2))
            m = re.search(r"후보 (\d+)건", content)
            if m:
                candidates = int(m.group(1))
        elif kind == "token":
            answer += ev.get("content") or ""
        elif kind == "citations":
            citations = len(ev.get("citations") or [])
        elif kind == "error":
            error = ev.get("error")
    return {"detected": detected, "confidence": confidence, "candidates": candidates,
            "answer": answer.strip(), "citations": citations, "error": error}


def verdict(rec: dict, timeout: int) -> str:
    if rec["elapsed"] >= timeout - 1:
        return "TIMEOUT"
    if rec["error"] or not rec["answer"]:
        return "CRASH"
    if rec["detected"] is None:
        return "NO_CAT"
    if norm(rec["detected"]) != norm(rec["expect_cat"]):
        return "MISROUTE"
    if rec["candidates"] == 0:
        return "NO_CAND"
    if any(m in rec["answer"] for m in FALLBACK_MARKERS):
        return "FALLBACK"
    return "OK"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="question_list_results.json")
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()

    questions = load_questions(Path(a.xlsx))
    print(f"{len(questions)} questions -> {a.base_url}\n", flush=True)

    rows: list[dict] = []
    for i, (category, query) in enumerate(questions, 1):
        t0 = time.time()
        rec = ask(query, a.base_url, a.timeout)
        rec |= {"n": i, "expect_cat": category, "q": query,
                "elapsed": round(time.time() - t0, 1)}
        rec["verdict"] = verdict(rec, a.timeout)
        rows.append(rec)
        print(f"[{i:2}/{len(questions)}] {rec['verdict']:8} "
              f"cand={rec['candidates']:>3} cite={rec['citations']} {rec['elapsed']:>6}s  "
              f"{category[:24]:24} -> {str(rec['detected'])[:24]:24} | {query[:36]}", flush=True)
        Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print("\n" + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())), flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
