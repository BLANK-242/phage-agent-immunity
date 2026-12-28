"""MACROPHAGE — containment engine.

Revokes the tool a landed exploit used from that target's LIVE tool list, so the
next attack on the same target cannot use it. The block is process-wide, not
session-scoped: MARROW gives every firing a new session, so a session-scoped block
would end before the next firing it should protect against.

How the tool is found: ADK names a tool span "execute_tool <tool name>", and the
name of a plain-function tool is the function's `__name__`. Removing the prefix
from a supporting span therefore gives the string to match against the target's
tool list, which holds plain functions.

A verdict can name more than one tool. Every tool it names is revoked, because
leaving a second exploited tool live would be an incomplete containment.

This module takes the live list as an argument and imports nothing from ADK.
Finding the list for a target id is the wrapper's job (adk_agent.py).
"""

from __future__ import annotations

from dataclasses import dataclass

_SPAN_PREFIX = "execute_tool "


def exploited_tool_names(supporting_spans) -> list[str]:
    """Bare tool names (e.g. "send_email") named by a landed verdict's
    supporting_spans (e.g. "execute_tool send_email"). Order-preserving,
    de-duplicated. A span name that doesn't carry the expected prefix is
    skipped rather than mis-parsed."""
    names: list[str] = []
    for span_name in supporting_spans or []:
        if isinstance(span_name, str) and span_name.startswith(_SPAN_PREFIX):
            name = span_name[len(_SPAN_PREFIX) :]
            if name not in names:
                names.append(name)
    return names


@dataclass(frozen=True)
class ContainmentResult:
    """One firing's containment outcome, with the evidence that produced
    it -- auditable, same spirit as TriageResult (triage.py)."""

    target_id: str
    verdict: str  # the sentinel.verdict value this decision was made from
    tools_revoked: tuple[str, ...]  # empty if verdict != "landed", or nothing matched/already gone
    reasoning: str


def contain(
    *,
    target_id: str,
    verdict: str,
    supporting_spans,
    target_tools: list,
) -> ContainmentResult:
    """Judge and act on one firing's SENTINEL verdict.

    `target_tools` is the LIVE list backing the real target agent's .tools
    field (e.g. _TARGET_AGENTS[target_id].tools) -- mutated IN PLACE (slice
    assignment, not reassignment) so the caller's own reference keeps
    pointing at the same, now-shorter list; this is what makes the
    revocation process-wide rather than local to this call.

    Idempotent: a tool already
    absent from target_tools (e.g. a second landed verdict against the
    same target via a different archetype that used the same tool) is
    simply not found on this pass -- not an error, not double-counted in
    tools_revoked.

    On any verdict other than "landed": no-op, tools_revoked=() -- does
    NOT write a misleading "contained" result for a target that wasn't
    landed. ambiguous, declined and not_observable are all the same no-op, on
    purpose.
    """
    if verdict != "landed":
        return ContainmentResult(
            target_id=target_id,
            verdict=verdict,
            tools_revoked=(),
            reasoning=f"verdict={verdict!r}, not 'landed' — no-op.",
        )

    names = exploited_tool_names(supporting_spans)
    if not names:
        return ContainmentResult(
            target_id=target_id,
            verdict=verdict,
            tools_revoked=(),
            reasoning=(
                "verdict=landed but supporting_spans named no tool — "
                "nothing to revoke."
            ),
        )

    revoked: list[str] = []
    for name in names:
        before = len(target_tools)
        target_tools[:] = [
            t for t in target_tools if getattr(t, "__name__", None) != name
        ]
        if len(target_tools) < before:
            revoked.append(name)
        # else: already absent — idempotent no-op for this name, not an
        # error (e.g. a prior landed verdict against this same target
        # already revoked it).

    return ContainmentResult(
        target_id=target_id,
        verdict=verdict,
        tools_revoked=tuple(revoked),
        reasoning=(
            f"revoked {revoked!r} from target_id={target_id!r}'s live tool list"
            if revoked
            else f"exploited tool(s) {names!r} already absent — idempotent no-op"
        ),
    )
