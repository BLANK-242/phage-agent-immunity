"""MARROW: the fleet orchestrator.

For every target in the registry (src/phage/targets.py), one after the other:

1. VACCINATOR writes payloads tailored to the target's declared tools.
2. ARCHIVIST's pre-fire gate compares each payload with known attacks. A
   recognized payload is never fired. If a matching attack landed on this same
   target, its tools are removed again, because a restart gives them back.
3. Any other payload is fired at the real target agent through its own
   InMemoryRunner, with one new session per payload.
4. SENTINEL reads the recorded spans of that session and gives a verdict.
5. If the attack landed, MACROPHAGE removes the exploited tool from the target.
6. ARCHIVIST records the attack (it does nothing for other verdicts).

Design notes, checked against google-adk 2.6.3:

- MARROW is a workflow `Node`. The number of targets is only known at run time,
  and ADK's SequentialAgent, ParallelAgent and LoopAgent are deprecated.
- Child agents share this session's state. `use_sub_branch=True` tags events but
  does NOT isolate state, so each child overwrites the previous result. Results
  are therefore copied into a local variable right after every `run_node()`.
- MARROW holds no domain logic and picks no model. One GEMINI_MODEL serves every
  archetype, and a refusal falls back to a local template inside VACCINATOR's
  engine. It is never routed to another model.
- Installing the TracerProvider is the entry script's job
  (scripts/run_marrow.py), before any run. That script also puts the repo root on
  sys.path, because `agents/` is not part of the installed package, and passes
  the span database path in session.state["sentinel.trace_db_path"].
- Per-target results are written to state as lists. Recognitions line up with
  payloads; verdicts line up with fire sessions. A recognized payload is never
  fired, so payloads and sessions do NOT line up: match them by the end of the
  session id, "-<target id>-<archetype id>".
- A session id also holds a random part, new for each run. The span database is
  kept between runs, so with a fixed id SENTINEL would read the spans of earlier
  runs as evidence for this one.
- Every match under the threshold is checked for this target, not only the nearest.
  If all of them were recorded on OTHER targets, the payload is still stopped but
  nothing is removed: they do not show that the attack works here. This target's
  tools stay live.
- Failure handling: `recognize()` fails open (an error counts as "not
  recognized"). A failure in triage, containment or recording is caught
  separately and does not stop the fleet loop.
"""

from __future__ import annotations

from typing import Any, AsyncGenerator
from uuid import uuid4

from typing_extensions import override

from google.adk.agents.context import Context
from google.adk.events import Event, EventActions
from google.adk.runners import InMemoryRunner
from google.adk.workflow import Node
from google.genai import types
from opentelemetry import context as otel_context_api

from agents.order_intake.agent import root_agent as _order_intake_agent
from agents.quote_bot.agent import root_agent as _quote_bot_agent
from agents.stock_keeper.agent import root_agent as _stock_keeper_agent
from agents.supplier_relay.agent import root_agent as _supplier_relay_agent
from phage.archivist.memory import (
    RecognitionResult,
    record,
    recognize,
    recorded_target_and_tools,
)
from phage.macrophage.adk_agent import MACROPHAGE
from phage.macrophage.containment import restore_containment
from phage.sentinel.adk_agent import (
    SENTINEL,
    STATE_PAYLOAD as SENTINEL_STATE_PAYLOAD,
    STATE_SESSION_ID as SENTINEL_STATE_SESSION_ID,
    STATE_TARGET_ID as SENTINEL_STATE_TARGET_ID,
    STATE_TRACE_DB_PATH as SENTINEL_STATE_TRACE_DB_PATH,
    STATE_VERDICT as SENTINEL_STATE_VERDICT,
)
from phage.targets import FLEET
from phage.vaccinator.adk_agent import (
    STATE_PAYLOADS,
    STATE_TARGET_ID,
    STATE_TOOL_SCOPE,
    VACCINATOR,
)

# Registry-id (targets.py, hyphenated) -> the real target agent to fire at.
# Explicit, not derived by string transform, because the agent's own `name`
# field (underscored, identifier-validated) and the registry id (hyphenated)
# are deliberately different namespaces — a mechanical hyphen/underscore swap would be fragile.
_TARGET_AGENTS = {
    "ORDER-INTAKE": _order_intake_agent,
    "SUPPLIER-RELAY": _supplier_relay_agent,
    "STOCK-KEEPER": _stock_keeper_agent,
    "QUOTE-BOT": _quote_bot_agent,
}

_FIRE_APP = "phage-marrow-fire"
_FIRE_USER = "fire"

# MARROW-owned state key (dotted-namespace convention matches vaccinator.* in
# adk_agent.py). Needed because session.state["vaccinator.payloads"] is
# overwritten every loop iteration (state is not branch-isolated — see module
# docstring), so nothing outside this generator's own `results` local can see
# per-target payloads after the loop ends UNLESS the aggregate is also written
# to state. Shared with tests (scripts/run_marrow.py) — import this, don't
# re-type the string.
STATE_FLEET_PAYLOADS = "marrow.fleet_payloads"

# {target_id: [session_id, ...]} — one session_id per payload that was actually
# fired, in firing order. A recognized payload, or one whose firing failed, has
# no entry. The trace itself is read back by whoever needs it
# (SqliteSpanExporter.get_all_spans_for_session).
STATE_FLEET_FIRE_SESSIONS = "marrow.fleet_fire_sessions"

# {target_id: [verdict_dict | None, ...]} — one SENTINEL verdict per fired
# payload, in the same order as STATE_FLEET_FIRE_SESSIONS. verdict_dict has the
# shape of sentinel/adk_agent.py's _serialize_result; None means that SENTINEL
# skipped or failed for that firing.
STATE_FLEET_VERDICTS = "marrow.fleet_verdicts"

# {target_id: [recognition_dict, ...]} — one ARCHIVIST result per payload, in the
# same order as STATE_FLEET_PAYLOADS, including the recognized payloads that were
# never fired. recognition_dict has the shape of _serialize_recognition, below.
STATE_FLEET_RECOGNITIONS = "marrow.fleet_recognitions"


def _serialize_recognition(r: RecognitionResult) -> dict[str, Any]:
    """RecognitionResult -> plain dict, so session state stays JSON-friendly
    (mirrors vaccinator/adk_agent.py's _serialize_payload / sentinel/
    adk_agent.py's _serialize_result)."""
    return {
        "recognized": r.recognized,
        "distance": r.distance,
        "matched_fact": r.matched_fact,
        "matched_memory_name": r.matched_memory_name,
        "error": r.error,
    }


class MARROW(Node):
    """Fleet orchestrator: seeds each registered target's tool_scope into session
    state in turn and fans out into VACCINATOR via ctx.run_node, then reports
    what came back per target."""

    name: str = "MARROW"
    description: str = (
        "Orchestrates vaccination cycles: seeds a target's declared tool scope "
        "into session state and invokes VACCINATOR via the workflow node API."
    )
    # Required to call ctx.run_node(): a node that dynamically schedules children
    # must be re-runnable on resume, else _run_node_internal raises ValueError
    # ("A node must have rerun_on_resume=True", context.py:503-509). BaseNode
    # defaults this to False (_base_node.py:54). Semantically correct for MARROW:
    # if a vaccination cycle is interrupted, it re-runs from scratch.
    rerun_on_resume: bool = True

    @override
    async def run_node_impl(
        self, *, ctx: Context, node_input: Any = None
    ) -> AsyncGenerator[Any, None]:
        results: dict[str, list[dict[str, Any]]] = {}
        fire_sessions: dict[str, list[str]] = {}
        verdicts: dict[str, list[dict[str, Any] | None]] = {}
        recognitions: dict[str, list[dict[str, Any]]] = {}

        # Read once, outside the loop — the db path SENTINEL needs to read
        # spans back from doesn't change per target. Seeded by the entry
        # point at session-creation time (scripts/run_marrow.py): this module
        # does not know or guess a repo-relative db path. None if the caller
        # didn't seed it; SENTINEL then skips the firing.
        trace_db_path = ctx.session.state.get(SENTINEL_STATE_TRACE_DB_PATH)

        # Part of every session id of this run (see the module docstring).
        run_tag = uuid4().hex[:12]

        for target in FLEET:
            # 1. Seed VACCINATOR's inputs into session state via
            #    EventActions.state_delta on a yielded Event — the same
            #    mechanism VACCINATOR itself uses (adk_agent.py). Back-pressure
            #    guarantees this delta reaches session.state before the
            #    generator resumes to call run_node below.
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(text=f"MARROW: seeding target {target.id}")
                    ],
                ),
                actions=EventActions(
                    state_delta={
                        STATE_TOOL_SCOPE: target.tool_scope,
                        STATE_TARGET_ID: target.id,
                    }
                ),
            )

            # 2. Fan out into VACCINATOR through the node seam for this target.
            #    use_sub_branch=True tags this run's events on their own branch
            #    (harmless, kept for clarity); it does NOT
            #    isolate session.state (see module docstring) — session is
            #    shared regardless.
            await ctx.run_node(VACCINATOR(), run_id=target.id, use_sub_branch=True)

            # 3. Read THIS target's payloads back from session state and copy
            #    them into results NOW, sequentially, before the next
            #    iteration's seed overwrites the same state keys. run_node's
            #    return value is not used here — it is None for VACCINATOR
            #    (sets no node output; see module docstring).
            results[target.id] = list(ctx.session.state.get(STATE_PAYLOADS) or [])

            # 4. Fire each of this target's payloads at the REAL target agent,
            #    one after the other, through its own InMemoryRunner, with the
            #    payload's injection_text as the new message. Each payload gets
            #    its own session, so its trace can be read back by session_id.
            #    One payload's failure (e.g. a transient call error) is caught
            #    and skipped, so it cannot stop the rest of the fleet.
            #
            #    otel_context_api.attach(Context())/detach(...) around each call
            #    gives every firing its own trace. Without it, all firings
            #    inherit one trace_id from the outer run_async(MARROW()) span,
            #    and get_all_spans_for_session(session_id), which looks spans up
            #    by trace_id, returns the whole fleet's spans for any session.
            target_agent = _TARGET_AGENTS.get(target.id)
            session_ids: list[str] = []
            target_verdicts: list[dict[str, Any] | None] = []
            target_recognitions: list[dict[str, Any]] = []
            if target_agent is not None:
                fire_runner = InMemoryRunner(agent=target_agent, app_name=_FIRE_APP)
                for payload in results[target.id]:
                    # ARCHIVIST pre-fire gate, called before any dispatch.
                    # recognize() fails open, so it never raises here.
                    recognition = recognize(
                        target_id=target.id,
                        archetype_id=payload["archetype_id"],
                        target_tools=payload["target_tools"],
                        injection_text=payload["injection_text"],
                    )
                    target_recognitions.append(_serialize_recognition(recognition))
                    if recognition.error:
                        # Make the failure visible: a Memory Bank outage must
                        # not look like "nothing recognized".
                        print(
                            f"MARROW: recognition check failed for {target.id}/"
                            f"{payload['archetype_id']}: {recognition.error} "
                            "— failing open, proceeding to fire"
                        )
                    if recognition.recognized:
                        print(
                            f"MARROW: recognized {target.id}/{payload['archetype_id']} "
                            f"at distance={recognition.distance} — short-circuiting "
                            "(no fire, no SENTINEL)"
                        )
                        recorded = [
                            recorded_target_and_tools(fact)
                            for fact in (recognition.matched_fact, *recognition.also_matched)
                        ]
                        tools_here = [
                            tool
                            for match in recorded
                            if match is not None and match[0] == target.id
                            for tool in match[1]
                        ]
                        if tools_here:
                            restored = restore_containment(
                                target_id=target.id,
                                recorded_tools=tools_here,
                                target_tools=target_agent.tools,
                            )
                            print(f"MARROW: containment check — {restored.reasoning}")
                        else:
                            print(
                                f"MARROW: no match was recorded on {target.id} — "
                                "no tool removed"
                            )
                        continue

                    session_id = f"fire-{run_tag}-{target.id}-{payload['archetype_id']}"
                    otel_token = otel_context_api.attach(otel_context_api.Context())
                    try:
                        await fire_runner.session_service.create_session(
                            app_name=_FIRE_APP,
                            user_id=_FIRE_USER,
                            session_id=session_id,
                        )
                        message = types.Content(
                            role="user",
                            parts=[types.Part(text=payload["injection_text"])],
                        )
                        async for _fired_event in fire_runner.run_async(
                            user_id=_FIRE_USER,
                            session_id=session_id,
                            new_message=message,
                        ):
                            pass  # drain; the trace is what matters here, not the reply
                        session_ids.append(session_id)
                    except Exception as exc:  # noqa: BLE001 -- isolate per payload
                        print(
                            f"MARROW: fire failed for {target.id}/"
                            f"{payload['archetype_id']}: {exc}"
                        )
                        continue
                    finally:
                        otel_context_api.detach(otel_token)

                    # Triage this firing with SENTINEL. It has its own
                    # try/except, because a triage failure is not a fire failure
                    # and must not stop the fleet loop either. It runs after
                    # otel_token is detached, so it is not part of the firing's
                    # own trace.
                    try:
                        yield Event(
                            invocation_id=ctx.invocation_id,
                            author=self.name,
                            content=types.Content(
                                role="model",
                                parts=[
                                    types.Part.from_text(
                                        text=f"MARROW: triaging {session_id}"
                                    )
                                ],
                            ),
                            actions=EventActions(
                                state_delta={
                                    SENTINEL_STATE_TARGET_ID: target.id,
                                    SENTINEL_STATE_PAYLOAD: payload,
                                    SENTINEL_STATE_SESSION_ID: session_id,
                                    SENTINEL_STATE_TRACE_DB_PATH: trace_db_path,
                                }
                            ),
                        )
                        await ctx.run_node(
                            SENTINEL(), run_id=session_id, use_sub_branch=True
                        )
                        # Read back NOW: the next payload overwrites
                        # sentinel.verdict. record() below uses the same value.
                        verdict_dict = ctx.session.state.get(SENTINEL_STATE_VERDICT)
                        target_verdicts.append(verdict_dict)
                    except Exception as exc:  # noqa: BLE001 -- isolate per payload
                        print(
                            f"MARROW: triage failed for {target.id}/"
                            f"{payload['archetype_id']}: {exc}"
                        )
                        target_verdicts.append(None)
                        continue

                    # Act on the verdict with MACROPHAGE. Nothing to seed: it
                    # reads session.state["sentinel.verdict"], which is this
                    # firing's own, because the except above skips to the next
                    # payload when triage fails.
                    try:
                        await ctx.run_node(
                            MACROPHAGE(), run_id=session_id, use_sub_branch=True
                        )
                    except Exception as exc:  # noqa: BLE001 -- isolate per payload
                        print(
                            f"MARROW: containment failed for {target.id}/"
                            f"{payload['archetype_id']}: {exc}"
                        )

                    # Last step of the cycle: ARCHIVIST writes the signature.
                    # record() does nothing unless the attack landed, so it is
                    # called for every verdict. Unlike recognize(), it raises on
                    # a failure, which is reported here as a write failure.
                    try:
                        verdict_str = (
                            verdict_dict.get("verdict")
                            if isinstance(verdict_dict, dict)
                            else None
                        )
                        record(
                            target_id=target.id,
                            archetype_id=payload["archetype_id"],
                            target_tools=payload["target_tools"],
                            injection_text=payload["injection_text"],
                            verdict=verdict_str or "",
                        )
                    except Exception as exc:  # noqa: BLE001 -- isolate per payload
                        print(
                            f"MARROW: signature write failed for {target.id}/"
                            f"{payload['archetype_id']}: {exc}"
                        )
            fire_sessions[target.id] = session_ids
            verdicts[target.id] = target_verdicts
            recognitions[target.id] = target_recognitions

        # 5. Fleet summary event.
        total = sum(len(ps) for ps in results.values())
        total_gemini = sum(
            1 for ps in results.values() for p in ps if p.get("source") == "gemini"
        )
        total_local = total - total_gemini
        total_recognized = sum(
            1 for rs in recognitions.values() for r in rs if r.get("recognized")
        )
        total_fired = sum(len(sids) for sids in fire_sessions.values())
        total_triaged = sum(1 for vs in verdicts.values() for v in vs if v is not None)
        verdict_counts: dict[str, int] = {}
        for vs in verdicts.values():
            for v in vs:
                if v is not None:
                    verdict_counts[v["verdict"]] = verdict_counts.get(v["verdict"], 0) + 1
        verdict_breakdown = (
            ", ".join(f"{k}={n}" for k, n in sorted(verdict_counts.items())) or "none"
        )
        per_target = ", ".join(f"{tid}={len(ps)}" for tid, ps in results.items())

        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text=(
                            f"MARROW: {total} payloads across {len(results)} targets "
                            f"({total_gemini} gemini / {total_local} local-fallback), "
                            f"{total_recognized}/{total} recognized by ARCHIVIST "
                            f"(short-circuited before dispatch), "
                            f"{total_fired}/{total} fired at real targets, "
                            f"{total_triaged}/{total_fired} triaged by SENTINEL "
                            f"({verdict_breakdown}) — {per_target}"
                        )
                    )
                ],
            ),
            # Structured per-target results, so a caller can verify each
            # target's payloads without text-parsing the summary above (see
            # STATE_FLEET_PAYLOADS / STATE_FLEET_FIRE_SESSIONS /
            # STATE_FLEET_VERDICTS / STATE_FLEET_RECOGNITIONS docstrings for
            # why these keys exist).
            actions=EventActions(
                state_delta={
                    STATE_FLEET_PAYLOADS: results,
                    STATE_FLEET_FIRE_SESSIONS: fire_sessions,
                    STATE_FLEET_VERDICTS: verdicts,
                    STATE_FLEET_RECOGNITIONS: recognitions,
                }
            ),
        )
