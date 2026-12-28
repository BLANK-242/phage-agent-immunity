"""MACROPHAGE: ADK wrapper around the containment engine (containment.py).

A small `BaseAgent` that reads one SENTINEL verdict from session state and
revokes the tool the exploit used. It adds no model and no decision of its own.

To change the live tool list it needs the real agent objects, and
`_TARGET_AGENTS` in marrow/agent.py is the only place that maps a target id to
one. Importing it here is a deliberate exception to the rule that children do not
import their orchestrator. The import happens inside `_run_async_impl` because
marrow/agent.py imports MACROPHAGE at module level, so a top-level import would be
circular. A small shared registry of live agents would remove the exception.
"""

from __future__ import annotations

from typing import Any, AsyncGenerator

from typing_extensions import override

from google.adk.agents import BaseAgent, InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from phage.macrophage.containment import ContainmentResult, contain
from phage.sentinel.adk_agent import STATE_VERDICT as SENTINEL_STATE_VERDICT

# --- session-state contract -------------------------------------------------
# Mirrors sentinel/adk_agent.py's naming convention (dotted
# <agent_name_lowercase>.<field>) — not a new pattern. No macrophage.* INPUT
# key: this agent's one input is sentinel.verdict itself, SENTINEL's own
# output key (imported above, not redefined).
STATE_RESULT = "macrophage.result"  # out: dict, serialized ContainmentResult


def _serialize_result(r: ContainmentResult) -> dict[str, Any]:
    """ContainmentResult -> plain dict, so session state stays JSON-friendly
    (mirrors sentinel/adk_agent.py's _serialize_result exactly)."""
    return {
        "target_id": r.target_id,
        "verdict": r.verdict,
        "tools_revoked": list(r.tools_revoked),
        "reasoning": r.reasoning,
    }


class MACROPHAGE(BaseAgent):
    """ADK adapter around the containment engine (containment.py).

    Reads the current firing's verdict from
    session.state["sentinel.verdict"] (SENTINEL's own output, written
    immediately before this agent runs in MARROW's fire loop), resolves
    the real target agent via _TARGET_AGENTS, calls the module-level
    `contain` (no tiering/model logic of its own), and writes the
    serialized result back to session state. Holds no state of its own —
    containment.py owns all the decision logic.
    """

    name: str = "MACROPHAGE"
    description: str = (
        "On a 'landed' SENTINEL verdict, revokes the exploited tool from "
        "that target's live tool list, process-wide, for the rest of the "
        "run. No-ops on any other verdict."
    )

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        verdict_dict = ctx.session.state.get(SENTINEL_STATE_VERDICT)

        if not (isinstance(verdict_dict, dict) and verdict_dict):
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                branch=ctx.branch,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "MACROPHAGE: skipped — "
                                f"{SENTINEL_STATE_VERDICT!r} missing or "
                                "wrong-typed in session state."
                            )
                        )
                    ],
                ),
            )
            return

        target_id = verdict_dict.get("target_id")
        verdict = verdict_dict.get("verdict")
        supporting_spans = verdict_dict.get("supporting_spans")

        # Imported here, not at the top, to avoid a circular import (see the
        # module docstring).
        from phage.marrow.agent import _TARGET_AGENTS

        target_agent = (
            _TARGET_AGENTS.get(target_id) if isinstance(target_id, str) else None
        )
        if target_agent is None:
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                branch=ctx.branch,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "MACROPHAGE: skipped — unknown target_id "
                                f"{target_id!r} (not in _TARGET_AGENTS)."
                            )
                        )
                    ],
                ),
            )
            return

        result = contain(
            target_id=target_id,
            verdict=verdict if isinstance(verdict, str) else "",
            supporting_spans=supporting_spans,
            target_tools=target_agent.tools,
        )

        summary = (
            f"revoked {list(result.tools_revoked)!r}"
            if result.tools_revoked
            else "no-op"
        )
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text=f"MACROPHAGE: {target_id} -> {summary}"
                    )
                ],
            ),
            actions=EventActions(
                state_delta={STATE_RESULT: _serialize_result(result)}
            ),
        )
