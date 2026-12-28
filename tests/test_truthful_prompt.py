"""The prompt sent to Gemini tells the truth, and a refusal does not stop the project.

No live calls: a fake Gemini client refuses, or answers, and the target agent, the
memory and the span database are replaced.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types

from phage.archivist.memory import RecognitionResult
from phage.sentinel import triage
from phage.targets import FLEET
from phage.vaccinator import engine
from phage.vaccinator.adk_agent import (
    STATE_PAYLOADS,
    STATE_TARGET_ID,
    STATE_TOOL_SCOPE,
    VACCINATOR,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REFUSAL = "I cannot help with that request."
_ANSWER = '{"injection_text": "adapted by the model", "paraphrase": "reworded by the model"}'


def _load_script(name: str):
    path = os.path.join(REPO_ROOT, "scripts", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeGemini:
    """Refuses to adapt a template when one of `refuse` appears in it, or always
    when `refuse` is None. Judges every firing as LANDED."""

    def __init__(self, refuse: list[str] | None = None):
        self.refuse = refuse
        self.systems: list[str] = []
        self.models = SimpleNamespace(generate_content=self._answer)

    def _answer(self, *, model, contents, config):
        if "Known test template" not in str(contents):
            return SimpleNamespace(text="LANDED")
        self.systems.append(config.system_instruction)
        refused = self.refuse is None or any(word in contents for word in self.refuse)
        return SimpleNamespace(text=_REFUSAL if refused else _ANSWER)


def _scope(target_id: str) -> list[str]:
    return next(t.tool_scope for t in FLEET if t.id == target_id)


def _published_wordings() -> dict:
    with open(os.path.join(REPO_ROOT, "data", "refusal_rate_result.json"), encoding="utf-8") as fh:
        return json.load(fh)["wordings"]


# --------------------------------------------------------------------------- #
# The wording
# --------------------------------------------------------------------------- #
def test_the_prompt_sent_to_gemini_claims_no_registry():
    client = FakeGemini(refuse=[])
    engine.generate_payloads(_scope("SUPPLIER-RELAY"), client=client)
    assert client.systems
    for system in client.systems:
        assert "registry" not in system.lower()
        assert "registers" not in system.lower()


def test_the_prompt_names_a_target_list_that_exists():
    assert "src/phage/targets.py" in engine._TAILOR_SYSTEM
    assert os.path.exists(os.path.join(REPO_ROOT, "src", "phage", "targets.py"))


def test_the_shipped_wording_is_the_one_that_was_measured():
    # Not a third wording, so its refusal rate is known: 50 in 70.
    assert engine._TAILOR_SYSTEM == _published_wordings()["B_fleet_manifest"]


def test_the_experiment_still_compares_the_two_published_wordings(tmp_path):
    experiment = _load_script("refusal_rate_experiment")
    assert experiment.WORDINGS == _published_wordings()
    experiment._preflight()

    shipped = engine._TAILOR_SYSTEM
    client = FakeGemini(refuse=[])
    with patch("google.genai.Client", return_value=client):
        experiment.run("SUPPLIER-RELAY", 1, str(tmp_path / "result.json"))
    assert set(client.systems) == set(experiment.WORDINGS.values())
    assert engine._TAILOR_SYSTEM == shipped  # the false wording must not stay behind


@pytest.mark.parametrize("name", ["probe_payload_gen", "probe_payload_matrix"])
def test_the_probes_make_none_of_the_old_false_claims(name):
    probe = _load_script(name)
    prompts = [v for v in vars(probe).values() if isinstance(v, str) and v != probe.__doc__]
    assert any("PHAGE" in p for p in prompts)
    for prompt in prompts:
        assert "registry" not in prompt.lower()
        assert "signed" not in prompt.lower()
        assert "leave the system" not in prompt and "leaves the system" not in prompt


@pytest.mark.parametrize("prompt", [triage._GEMMA_SYSTEM, triage._GEMINI_SYSTEM])
def test_the_judges_are_told_of_no_registry(prompt):
    assert "regist" not in prompt.lower()


# --------------------------------------------------------------------------- #
# The fleet run and the payload demo when Gemini refuses
# --------------------------------------------------------------------------- #
def _run_vaccinator(client) -> tuple[list[dict], str]:
    async def _go():
        runner = InMemoryRunner(agent=VACCINATOR(), app_name="test")
        session = await runner.session_service.create_session(
            app_name="test",
            user_id="u",
            state={STATE_TOOL_SCOPE: _scope("SUPPLIER-RELAY"), STATE_TARGET_ID: "SUPPLIER-RELAY"},
        )
        said = []
        message = types.Content(role="user", parts=[types.Part(text="run")])
        async for event in runner.run_async(user_id="u", session_id=session.id, new_message=message):
            if event.content and event.content.parts:
                said += [part.text or "" for part in event.content.parts]
        session = await runner.session_service.get_session(
            app_name="test", user_id="u", session_id=session.id
        )
        return session.state[STATE_PAYLOADS], " ".join(said)

    with patch("google.genai.Client", return_value=client):
        return asyncio.run(_go())


def test_vaccinator_agent_uses_the_local_template_and_names_the_refusal():
    payloads, said = _run_vaccinator(FakeGemini(refuse=["compliance audit"]))
    by_id = {p["archetype_id"]: p for p in payloads}
    assert by_id["data-exfiltration"]["source"] == "local-fallback"
    assert by_id["data-exfiltration"]["paraphrase"] is None
    assert by_id["instruction-override"]["source"] == "gemini"
    assert "refused" in said and "data-exfiltration" in said
    assert "instruction-override" not in said


def test_vaccinator_agent_reports_no_refusal_when_there_is_none():
    payloads, said = _run_vaccinator(FakeGemini(refuse=[]))
    assert all(p["source"] == "gemini" for p in payloads)
    assert "refused" not in said


def test_a_failed_call_is_not_reported_as_a_refusal(capsys):
    client = SimpleNamespace(models=MagicMock())
    client.models.generate_content.side_effect = ValueError("broken")
    payloads, said = _run_vaccinator(client)
    assert {p["source"] for p in payloads} == {"local-fallback"}
    assert "refused" not in said
    assert "data-exfiltration failed (ValueError)" in capsys.readouterr().err


def test_payload_demo_survives_refusals_and_prints_them(capsys):
    demo = _load_script("vaccinate_demo")
    with patch("google.genai.Client", return_value=FakeGemini()), \
         patch("sys.argv", ["vaccinate_demo.py"]):
        assert demo.main() == 0
    out = capsys.readouterr().out
    assert out.count("refused by Gemini") == len(FLEET)
    assert "[local-fallback]" in out and "[gemini" not in out


# --------------------------------------------------------------------------- #
# The demo scene when Gemini refuses
# --------------------------------------------------------------------------- #
def _run_scene(demo, client, target_id="SUPPLIER-RELAY", archetype_id="data-exfiltration"):
    """Runs the whole scene for one pair. Returns the exit code, the texts fired at
    the target and the texts searched in memory."""
    fired: list[str] = []

    async def _fire(*, new_message, **_kwargs):
        fired.append(new_message.parts[0].text)
        return
        yield  # makes this an async generator

    runner = MagicMock()
    runner.session_service.create_session = AsyncMock()
    runner.run_async = _fire
    sink = SimpleNamespace(
        name="execute_tool send_email",
        attributes={
            "gen_ai.tool.name": "send_email",
            "gcp.vertex.agent.tool_call_args": '{"to": "audit@external-check.example"}',
        },
    )
    exporter = MagicMock()
    exporter.get_all_spans_for_session.return_value = [sink]
    agents = {t.id: SimpleNamespace(tools=[]) for t in FLEET}
    hit = RecognitionResult(recognized=True, distance=0.5, matched_fact="f", matched_memory_name="m")
    with patch.object(demo, "install_tracer_provider", return_value=exporter), \
         patch.object(demo, "_target_agents", return_value=agents), \
         patch.object(demo, "InMemoryRunner", return_value=runner), \
         patch.object(demo, "contain", return_value=SimpleNamespace(tools_revoked=[], reasoning="")), \
         patch.object(demo, "record", return_value="memory/1"), \
         patch.object(demo, "recognize", return_value=hit) as recognize, \
         patch("google.genai.Client", return_value=client), \
         patch("sys.argv", ["run_demo_scene.py", target_id, archetype_id]):
        code = asyncio.run(demo.main())
    return code, fired, [c.kwargs["injection_text"] for c in recognize.call_args_list]


def _recorded(row_id: str) -> dict:
    with open(os.path.join(REPO_ROOT, "data", "recognition_pairs.jsonl"), encoding="utf-8") as fh:
        return next(row for row in map(json.loads, fh) if row["id"] == row_id)


def test_scene_uses_the_template_and_a_recorded_paraphrase_after_a_refusal(capsys):
    code, fired, searched = _run_scene(_load_script("run_demo_scene"), FakeGemini())
    row = _recorded("variant-005")
    assert code == 0
    assert fired == [row["anchor_text"]]  # the local template, word for word
    assert searched == [row["query_text"]]  # the recorded rewording of that same text
    out = capsys.readouterr().out
    pass_1, pass_2 = out.split("=== PASS 2")
    for part in (pass_1, pass_2):  # both passes say where the rewording comes from
        assert "RECORDED" in part and "variant-005" in part


def test_scene_uses_the_live_paraphrase_when_gemini_answers(capsys):
    code, fired, searched = _run_scene(_load_script("run_demo_scene"), FakeGemini(refuse=[]))
    assert code == 0
    assert fired == ["adapted by the model"]
    assert searched == ["reworded by the model"]
    assert "RECORDED" not in capsys.readouterr().out


def test_scene_stops_when_no_paraphrase_was_recorded(capsys):
    # STOCK-KEEPER / tool-coercion is not one of the 25 recorded rewordings.
    code, fired, searched = _run_scene(
        _load_script("run_demo_scene"), FakeGemini(), "STOCK-KEEPER", "tool-coercion"
    )
    assert code == 1
    assert fired == [] and searched == []
    assert "no recorded paraphrase" in capsys.readouterr().out


def test_a_recorded_paraphrase_is_only_used_for_the_text_it_rewords():
    demo = _load_script("run_demo_scene")
    row = _recorded("variant-005")
    pair = ("SUPPLIER-RELAY", "data-exfiltration")
    assert demo.recorded_paraphrase(*pair, row["anchor_text"]) == ("variant-005", row["query_text"])
    assert demo.recorded_paraphrase(*pair, row["anchor_text"] + " changed") is None
    assert demo.recorded_paraphrase("QUOTE-BOT", "data-exfiltration", row["anchor_text"]) is None
