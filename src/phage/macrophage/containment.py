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

The removal lives in memory only, so a restarted process has every tool back. The
recorded attack survives in ARCHIVIST: when MARROW meets it again on the same
target, `restore_containment` removes its tools again.

This module takes the live list as an argument and imports nothing from ADK.
Finding the list for a target id is the wrapper's job (adk_agent.py).
"""

from __future__ import annotations

from dataclasses import dataclass

from phage.sentinel.triage import decisive_tool_names
from phage.vaccinator.archetypes import classify_tool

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


def restore_containment(
    *, target_id: str, recorded_tools: list[str], target_tools: list
) -> ContainmentResult:
    """Remove again the tools of an attack that already landed on this target.

    `recorded_tools` comes from the stored signature of that attack, not from the
    payload that matched it. A signature is only stored after a landed verdict, so
    a false match (18 % of new attacks in the evaluation) still removes only tools
    that a landed attack aimed at on this same target. The signature lists every
    tool the attack aimed at: the ones that only read data are left in place.
    """
    names = [classify_tool(raw).name for raw in decisive_tool_names(recorded_tools)]
    return contain(
        target_id=target_id,
        verdict="landed",
        supporting_spans=[f"{_SPAN_PREFIX}{name}" for name in names],
        target_tools=target_tools,
    )
