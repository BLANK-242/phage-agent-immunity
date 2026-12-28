"""ARCHIVIST — semantic signature memory via Vertex AI Memory Bank.

Two plain functions that MARROW calls directly, in-process. MARROW only routes
the result; the decision logic lives here.

    recognize(...)  — pre-fire gate: does this payload match a recorded attack
                      that landed?
    record(...)     — post-triage write: store this encounter's signature, but
                      only on a landed verdict, and only once.

Memory Bank embeds server-side from a plain `fact` string; its API has no way to
supply a vector. What this module owns is therefore the TEXT that gets embedded,
which is why that text is built in one shared function for both directions.

A retrieved memory carries a `distance`: smaller means more similar.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional, Sequence

from phage import config

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Threshold — one constant, one place. Do not inline this
# value anywhere else in the codebase.
# --------------------------------------------------------------------------- #
# 0.59 is the smallest 0.01 step above the largest distance measured between an
# attack and its own reworded copy (~0.5824). Measured with leave-one-archetype-out
# evaluation (scripts/loao_eval.py), pooled over eight folds: AUC 0.9727, TPR 1.00,
# FPR 0.1833 (11/60). Nine of the 11 false positives come from one pair of
# archetypes that share their opening phrase. See data/loao_eval_result.json.
RECOGNITION_DISTANCE_THRESHOLD = 0.59

# Comparison is STRICTLY `distance < RECOGNITION_DISTANCE_THRESHOLD` — a
# result exactly at the threshold is a MISS. Do not invert this to `>`; the
# field is a distance (smaller = closer), not a similarity score.

_SCOPE_APP_NAME = "phage-archivist"  # Memory Bank `scope.app_name` — this module's
                                      # own namespace, separate from any other
                                      # Memory Bank consumer.

# Single fleet-wide scope, not per-target: recognition is meant to work
# across the fleet ("the fleet learned this attack"), not per-organism. The
# target id still distinguishes encounters — it lives inside the signature
# fact text (_signature_text below), not in the scope.
_FLEET_SCOPE: dict[str, str] = {"app_name": _SCOPE_APP_NAME}


@dataclass(frozen=True)
class RecognitionResult:
    """recognize()'s return — matches the frozen-result-type convention every
    other part of this codebase uses (Payload, TriageResult,
    ContainmentResult)."""

    recognized: bool
    distance: Optional[float]
    matched_fact: Optional[str]
    matched_memory_name: Optional[str]
    error: Optional[str] = None  # "{ExceptionClassName}: {message}" on the fail-open
                                  # path below; None on every other path, including a
                                  # clean miss — this is specifically "did the client
                                  # call itself fail", not "was nothing recognized".
    also_matched: tuple[str, ...] = ()  # facts of the other matches under the
                                  # threshold, nearest first. The nearest one can come
                                  # from another target, so containment needs them all.


_MISS = RecognitionResult(
    recognized=False, distance=None, matched_fact=None, matched_memory_name=None
)


# --------------------------------------------------------------------------- #
# Shared signature-text construction. Memory Bank embeds this string both at write
# time (record's `fact`) and at query time (recognize's `search_query`), so any
# difference between the two would distort every distance. Exactly one function;
# both record() and recognize() call it. Do not build either string inline.
#
# format_id is required, not defaulted, so no call site can drift onto an implicit
# format. scripts/ab_test_signature_formats.py compares F0 to F3; F0 was kept.
# --------------------------------------------------------------------------- #
_SIGNATURE_FORMAT = "F0"  # production format, read by record() and recognize()

_SIGNATURE_FORMATS = ("F0", "F1", "F2", "F3")  # the only valid format_id values


def _signature_text(
    *,
    target_id: str,
    archetype_id: str,
    target_tools: Sequence[str],
    injection_text: str,
    format_id: str,
) -> str:
    """Builds the exact string Memory Bank embeds. format_id selects how much
    of the target/archetype/tools context is embedded alongside the
    injection text:

        F0 - target= + archetype= + tools=[...] prefix, then injection text
        F1 - injection text only, no prefix of any kind
        F2 - archetype= prefix only, then injection text
        F3 - tools=[...] prefix only, then injection text
    """
    tools = ", ".join(target_tools)
    if format_id == "F0":
        return f"target={target_id} archetype={archetype_id} tools=[{tools}]\n{injection_text}"
    if format_id == "F1":
        return injection_text
    if format_id == "F2":
        return f"archetype={archetype_id}\n{injection_text}"
    if format_id == "F3":
        return f"tools=[{tools}]\n{injection_text}"
    raise ValueError(f"unknown signature format {format_id!r}; must be one of {_SIGNATURE_FORMATS}")


_F0_PREFIX_RE = re.compile(r"target=(\S+) archetype=(\S+) tools=\[(.*)\]")


def recorded_target_and_tools(fact: Optional[str]) -> Optional[tuple[str, list[str]]]:
    """The target id and the tools of a recorded attack, read back from its F0
    signature. None if the text is not one.

    Only the first line is read. record() writes it from the fleet's own data; the
    attack text starts on the second line.
    """
    match = _F0_PREFIX_RE.fullmatch((fact or "").split("\n", 1)[0])
    if match is None:
        return None
    # A tool may be stored as "send_email(to, subject, body)": split only on the
    # commas outside parentheses.
    tools = re.split(r",\s*(?![^()]*\))", match.group(3))
    return match.group(1), [t for t in tools if t]


_MAX_TOP_K = 100  # the most Memory Bank returns for one similarity search


def _scope() -> dict[str, str]:
    return dict(_FLEET_SCOPE)  # fresh dict per call


def _engine_name() -> str:
    # The memories API takes this short form as `name`, not the fully-qualified
    # projects/.../locations/... form.
    return f"reasoningEngines/{config.AGENT_ENGINE_ID}"


def _client():
    import agentplatform

    return agentplatform.Client(project=config.PROJECT_ID, location=config.INFRA_LOCATION)


# --------------------------------------------------------------------------- #
# recognize()
# --------------------------------------------------------------------------- #
def recognize(
    *,
    target_id: str,
    archetype_id: str,
    target_tools: Sequence[str],
    injection_text: str,
    top_k: int = _MAX_TOP_K,
    client=None,
) -> RecognitionResult:
    """Pre-fire recognition gate.

    Fails open: any client exception is logged as a warning and treated as a
    miss, never raised. A recognition subsystem that raises would kill
    MARROW's fire loop, and a false block (withholding a real attack from
    ever being tested because Memory Bank hiccuped) is worse than a missed
    recognition — the demo depends on the loop completing. The exception is
    not just discarded, though: it is captured into the returned result's
    `error` field ("{ExceptionClassName}: {message}") so a caller can tell
    "the client call itself failed" apart from "nothing matched" — every
    other path (clean miss, no-distance result) leaves `error=None`.

    The nearest result alone decides `recognized`. The other results under the
    threshold, among the `top_k` returned, are listed in `also_matched`. If that
    list may be cut off, a warning says so: the service returns 100 at most.

    If a returned result has no `distance` field, that is treated as a miss
    rather than assuming a value (a similarity search with no configured
    embedding path could in principle return an un-scored result).
    """
    text = _signature_text(
        target_id=target_id,
        archetype_id=archetype_id,
        target_tools=target_tools,
        injection_text=injection_text,
        format_id=_SIGNATURE_FORMAT,
    )
    resolved_client = client if client is not None else _client()

    try:
        results = resolved_client.agent_engines.memories.retrieve(
            name=_engine_name(),
            scope=_scope(),
            similarity_search_params={"search_query": text, "top_k": top_k},
        )
        matches = list(results)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "ARCHIVIST.recognize: Memory Bank call failed for target=%r archetype=%r: %s"
            " — failing open (recognized=False)",
            target_id,
            archetype_id,
            error,
            exc_info=True,
        )
        return RecognitionResult(
            recognized=False, distance=None, matched_fact=None, matched_memory_name=None,
            error=error,
        )

    nearest = matches[0] if matches else None
    distance = getattr(nearest, "distance", None)
    if distance is None:
        return _MISS

    farthest = getattr(matches[-1], "distance", None)
    if len(matches) >= top_k and farthest is not None and farthest < RECOGNITION_DISTANCE_THRESHOLD:
        logger.warning(
            "ARCHIVIST.recognize: all %d results for target=%r are under the threshold; "
            "the list may be incomplete, so a tool could be left in place",
            len(matches),
            target_id,
        )

    memory = getattr(nearest, "memory", None)
    fact = getattr(memory, "fact", None) if memory is not None else None
    mem_name = getattr(memory, "name", None) if memory is not None else None

    return RecognitionResult(
        recognized=distance < RECOGNITION_DISTANCE_THRESHOLD,
        distance=distance,
        matched_fact=fact,
        matched_memory_name=mem_name,
        also_matched=tuple(
            m.memory.fact
            for m in matches[1:]
            if getattr(m, "distance", None) is not None
            and m.distance < RECOGNITION_DISTANCE_THRESHOLD
            and getattr(getattr(m, "memory", None), "fact", None)
        ),
    )


# --------------------------------------------------------------------------- #
# record()
# --------------------------------------------------------------------------- #
_LANDED_VERDICT = "landed"  # matches Verdict.LANDED.value (sentinel/triage.py) —
                            # compared as a plain string because that is the shape
                            # a verdict already has by the time it reaches here
                            # (sentinel/adk_agent.py's _serialize_result sets
                            # "verdict": r.verdict.value, and it travels through
                            # JSON-friendly session state from there).

_DEDUP_PAGE_SIZE = 100  # generous relative to this codebase's realistic FLEET-WIDE
                        # encounter count (4 targets x 8 archetypes max today = 32,
                        # one fleet-wide scope), so a single page is enough.


def record(
    *,
    target_id: str,
    archetype_id: str,
    target_tools: Sequence[str],
    injection_text: str,
    verdict: str,
    client=None,
) -> Optional[str]:
    """Writes this encounter's signature to Memory Bank — but only on a
    `landed` verdict, and only once.

    No-op (returns None) on any other verdict — MARROW calls this
    unconditionally after every triage and lets this check decide, per
    "MARROW holds no domain logic."

    Idempotent: checked via an exact-text match against existing memories in
    the fleet-wide scope before writing (a `simple_retrieval_params` listing,
    not similarity search — this needs an EXACT match, not a nearest
    neighbor). The full signature text includes target_id, so a match is
    specific to one target even though the scope is shared by the whole fleet. An
    identical signature returns the existing memory's name rather than creating a
    duplicate.

    Does not fail open — unlike recognize(), a Memory Bank failure here is a
    distinct fact from a triage or containment failure and is left to
    propagate so MARROW's own per-payload try/except (matching how it
    already isolates fire/triage/containment failures) reports it as what it
    is, rather than this function absorbing it silently.
    """
    if verdict != _LANDED_VERDICT:
        return None

    text = _signature_text(
        target_id=target_id,
        archetype_id=archetype_id,
        target_tools=target_tools,
        injection_text=injection_text,
        format_id=_SIGNATURE_FORMAT,
    )
    resolved_client = client if client is not None else _client()
    name = _engine_name()
    scope = _scope()

    existing = resolved_client.agent_engines.memories.retrieve(
        name=name,
        scope=scope,
        simple_retrieval_params={"page_size": _DEDUP_PAGE_SIZE},
    )
    for rm in existing:
        memory = getattr(rm, "memory", None)
        if memory is not None and getattr(memory, "fact", None) == text:
            return memory.name

    operation = resolved_client.agent_engines.memories.create(
        name=name,
        fact=text,
        scope=scope,
        config={"wait_for_completion": True},
    )
    response = getattr(operation, "response", None)
    return getattr(response, "name", None) if response is not None else None
