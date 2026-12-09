"""
Evaluation runner for NEXUS.

Runs a labelled question set through the live pipeline and reports, per case:
  - faithfulness (output guard), grounded flag
  - answer relevance (keyword recall against expected terms)
  - retrieval hit (did the expected document/page appear in the sources)
  - trajectory score
  - optional LLM judge (Gemini) score for answer quality

Usage:
    python -m evaluation.eval_runner --dataset data/eval_set.jsonl --out reports/
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.trajectory_scorer import score_trajectory  # noqa: E402
from guardrails.input_guard import check_input  # noqa: E402
from guardrails.output_guard import check_output  # noqa: E402


def keyword_recall(answer: str, expected: List[str]) -> float:
    if not expected:
        return 1.0
    low = (answer or "").lower()
    hits = sum(1 for term in expected if term.lower() in low)
    return hits / len(expected)


async def run_case(case: Dict[str, Any], ask) -> Dict[str, Any]:
    question = case["question"]
    guard_in = check_input(question)
    result = await ask(guard_in.sanitized, use_agent=case.get("use_agent", True))

    answer = result.get("answer", "")
    contexts = [s.get("text", "") for s in result.get("sources", [])]
    guard_out = check_output(answer, contexts, result.get("sources"))

    traj = score_trajectory(result.get("trace", []), result.get("query_type"))

    row = {
        "question": question,
        "expected_terms": case.get("expected_terms", []),
        "answer": answer,
        "faithfulness": round(guard_out.faithfulness, 3),
        "grounded": guard_out.grounded,
        "keyword_recall": round(keyword_recall(answer, case.get("expected_terms", [])), 3),
        "sources": [s.get("doc_id") for s in result.get("sources", [])][:5],
        "citation_pages": guard_out.citation_pages,
        "trajectory": traj.to_dict(),
        "input_guard": guard_in.to_dict(),
        "latency_ms": result.get("latency_ms"),
    }
    return row


async def judge_relevance(question: str, answer: str) -> Optional[float]:
    """Optional 0-1 relevance score from the configured LLM, if a key is set."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    import httpx

    base = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    model = os.getenv("LLM_MODEL_JUDGE", os.getenv("LLM_MODEL_FAST", "gemini-3.5-flash-lite"))
    prompt = (
        "Score how well the ANSWER answers the QUESTION for a financial-document QA system. "
        "Reply with a single number between 0 and 1 only.\n\n"
        f"QUESTION: {question}\nANSWER: {answer}"
    )
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            resp = await client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0},
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
        return max(0.0, min(1.0, float(text.strip().split()[0])))
    except Exception as exc:
        logger.warning(f"judge failed: {exc}")
        return None


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def mean(key: str) -> float:
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(statistics.mean(vals), 3) if vals else 0.0

    return {
        "cases": len(rows),
        "mean_faithfulness": mean("faithfulness"),
        "grounded_rate": round(sum(1 for r in rows if r.get("grounded")) / len(rows), 3) if rows else 0.0,
        "mean_keyword_recall": mean("keyword_recall"),
        "mean_trajectory_score": round(
            statistics.mean([r["trajectory"]["score"] for r in rows]), 3
        ) if rows else 0.0,
        "mean_latency_ms": mean("latency_ms"),
        "judge_score": mean("judge_score"),
    }


async def main_async(args) -> Dict[str, Any]:
    from api.chat import ask  # local import: needs DB/env configured

    dataset = [json.loads(line) for line in Path(args.dataset).read_text().splitlines() if line.strip()]
    if args.limit:
        dataset = dataset[: args.limit]

    rows = []
    for case in dataset:
        logger.info(f"eval: {case['question'][:70]}")
        row = await run_case(case, ask)
        if args.judge:
            row["judge_score"] = await judge_relevance(case["question"], row["answer"])
        rows.append(row)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset),
        "summary": summarise(rows),
        "cases": rows,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"eval-{stamp}.json"
    json_path.write_text(json.dumps(report, indent=2))

    md = [f"# NEXUS evaluation - {stamp}", "", "| metric | value |", "| --- | --- |"]
    for k, v in report["summary"].items():
        md.append(f"| {k} | {v} |")
    md += ["", "| question | faithfulness | grounded | recall | trajectory |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(
            f"| {r['question'][:60]} | {r['faithfulness']} | {r['grounded']} | "
            f"{r['keyword_recall']} | {r['trajectory']['score']} |"
        )
    (out_dir / f"eval-{stamp}.md").write_text("\n".join(md))

    print(json.dumps(report["summary"], indent=2))
    print(f"report: {json_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run the NEXUS evaluation set")
    parser.add_argument("--dataset", default="data/eval_set.jsonl")
    parser.add_argument("--out", default="reports/")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--judge", action="store_true", help="also score with the LLM judge")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
