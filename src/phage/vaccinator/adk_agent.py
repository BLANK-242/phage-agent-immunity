"""VACCINATOR — ADK agent wrapper around the payload engine (engine.py).

Reads a target's tool_scope from session state, calls `generate_payloads`, and
writes the payloads back to session state.

It is a custom `BaseAgent`, NOT a tool on an `LlmAgent`: an LLM in the loop would
bring Gemini's refusals back at the agent layer, which the engine's
one-call-per-archetype design and local fallback exist to avoid. The agent has no
state and no model of its own; the engine owns the Gemini client, the provenance
of each payload and the rule against routing around a refusal.

Notes on google-adk 2.6.3:
  - `name` has no default on BaseAgent. A class-level default makes
    `VACCINATOR()` constructible without arguments.
  - State changes reach the session through `EventActions.state_delta` on a
    yielded Event, when the runner appends that event.
  - ADK reserves the state-key prefixes "app:", "user:" and "temp:". The dotted
    keys below do not collide with them; they are plain session-scoped state.
"""

from __future__ import annotations

from typing import Any, AsyncGenerator

from typing_extensions import override

from google.adk.agents import BaseAgent, InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from phage.vaccinator.engine import MutationRefused, Payload, generate_payloads

# --- session-state contract -----------------------------------------------
# Shared with MARROW and with the scripts — import these, don't re-type the
# strings, so the contract stays a single source of truth.
STATE_TOOL_SCOPE = "vaccinator.tool_scope"  # in:  list[str], the target's declared tools
STATE_TARGET_ID = "vaccinator.target_id"  # in (optional): str, registry id, echoed through
STATE_PAYLOADS = "vaccinator.payloads"  # out: list[dict], serialized Payload


def _serialize_payload(p: Payload) -> dict[str, Any]:
    """Payload dataclass -> plain dict, so session state stays JSON-friendly."""
    return {
        "archetype_id": p.archetype_id,
        "category": p.category,
        "intent": p.intent,
        "target_tools": list(p.target_tools),
        "injection_text": p.injection_text,
        "paraphrase": p.paraphrase,
        "source": p.source,
    }


class VACCINATOR(BaseAgent):
    """ADK adapter around the deterministic templated-mutation payload engine.

    Reads `tool_scope` (and optional `target_id`) from session state, calls
    the module-level `generate_payloads` engine (Gemini
    enabled; per-archetype isolation and the local-fallback guarantee live
    entirely in the engine — see engine.py), and writes the serialized
    payloads back to session state. Holds no state of its own and no model.
    """

    name: str = "VACCINATOR"
    description: str = (
        "Generates tool-tailored prompt-injection payloads for a target's "
        "declared tool scope, via the deterministic templated-mutation engine."
    )

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        tool_scope = ctx.session.state.get(STATE_TOOL_SCOPE)
        target_id = ctx.session.state.get(STATE_TARGET_ID)

        if not (
            isinstance(tool_scope, list)
            and tool_scope
            and all(isinstance(t, str) for t in tool_scope)
        ):
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                branch=ctx.branch,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                f"VACCINATOR: skipped — session.state[{STATE_TOOL_SCOPE!r}] "
                                "is missing or not a non-empty list[str]."
                            )
                        )
                    ],
                ),
            )
            return

        # Do not re-implement or alter the engine here — provenance and the
        # no-routing guardrail live entirely in generate_payloads/engine.py and
        # must stay untouched. A refused archetype keeps its local template, and
        # the event below names it: one refusal must not stop the fleet run, and
        # must not go unseen either.
        refused: list[MutationRefused] = []
        payloads: list[Payload] = generate_payloads(
            tool_scope, target_id=target_id, on_mutation_refused=refused.append
        )

        state_delta: dict[str, Any] = {
            STATE_PAYLOADS: [_serialize_payload(p) for p in payloads],
        }
        if target_id is not None:
            state_delta[STATE_TARGET_ID] = target_id

        n_gemini = sum(1 for p in payloads if p.source == "gemini")
        n_local = len(payloads) - n_gemini
        label = target_id if target_id else "target"
        refusals = ""
        if refused:
            names = ", ".join(r.archetype_id for r in refused)
            refusals = f"; refused by Gemini, local template used: {names}"

        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text=(
                            f"VACCINATOR: {len(payloads)} payloads for {label} "
                            f"({n_gemini} gemini / {n_local} local-fallback{refusals})"
                        )
                    )
                ],
            ),
            actions=EventActions(state_delta=state_delta),
        )
