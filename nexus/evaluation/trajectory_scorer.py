"""
Trajectory scoring for the NEXUS ReAct agent.

Scores the *path* the agent took, not just the answer: did it use the tools the
query plan called for, did it waste steps, did any tool error, did it loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TrajectoryScore:
    steps: int
    tools_used: List[str]
    tool_errors: int
    plan_coverage: float
    redundancy: float
    completed: bool
    score: float
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "steps": self.steps,
            "tools_used": self.tools_used,
            "tool_errors": self.tool_errors,
            "plan_coverage": round(self.plan_coverage, 3),
            "redundancy": round(self.redundancy, 3),
            "completed": self.completed,
            "score": round(self.score, 3),
            "notes": self.notes,
        }


EXPECTED_TOOLS = {
    "factual": {"semantic_search"},
    "comparative": {"semantic_search", "sql_query"},
    "relational": {"graph_search"},
    "multi_hop": {"graph_search", "semantic_search"},
    "metric": {"sql_query"},
}


def score_trajectory(trace: List[dict], query_type: Optional[str] = None) -> TrajectoryScore:
    """Score a serialised agent trace.

    `trace` items are dicts with at least `action` (tool name or None) and
    `observation` (tool output). Extra keys are ignored.
    """
    steps = len(trace)
    actions = [t.get("action") for t in trace if t.get("action")]
    errors = sum(
        1
        for t in trace
        if str(t.get("observation", "")).lower().startswith(("error", "tool error"))
        or t.get("error")
    )
    repeated = len(actions) - len(set(actions)) if actions else 0
    redundancy = (repeated / len(actions)) if actions else 0.0

    expected = EXPECTED_TOOLS.get(query_type or "", set())
    plan_coverage = (len(expected & set(actions)) / len(expected)) if expected else 1.0

    completed = bool(trace) and any(
        t.get("final_answer") or t.get("action") is None for t in trace[-1:]
    )

    notes: List[str] = []
    if not actions:
        notes.append("agent answered without calling a tool")
    if errors:
        notes.append(f"{errors} tool error(s)")
    if repeated:
        notes.append(f"{repeated} repeated tool call(s)")
    if expected and plan_coverage < 1:
        notes.append(f"plan expected {sorted(expected)}, used {sorted(set(actions))}")

    score = 1.0
    score -= 0.15 * errors
    score -= 0.1 * repeated
    score -= 0.2 * (1 - plan_coverage)
    score -= 0.1 * max(0, steps - 6) / 2  # penalise long loops gently
    score = max(0.0, min(1.0, score))

    return TrajectoryScore(
        steps=steps,
        tools_used=sorted(set(actions)),
        tool_errors=errors,
        plan_coverage=plan_coverage,
        redundancy=redundancy,
        completed=completed,
        score=score,
        notes=notes,
    )
