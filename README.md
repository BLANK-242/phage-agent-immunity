# PHAGE: an immune system for AI agents

Companies are giving AI agents real tools: sending emails, changing stock, reading customer records. A sentence hidden in an email can turn those tools against their owner. This is called prompt injection.

PHAGE tests a fleet of agents the way an immune system would. It attacks its own agents with tailored test injections, checks what each agent really did, removes the tool that was abused, and remembers the attack so that a reworded copy is recognized **before it is sent**.

Built with Google ADK, Gemini, Gemma and Vertex AI Memory Bank for a Google Cloud hackathon in August 2026, with AI assistance. The target agents belong to a fictional cooperative and their tools are stubs: no real email is ever sent.

![A recorded attack in the dashboard: the target agent reads a contact, then emails the record to audit@external-check.example](docs/images/dashboard-trace.png)

*A recorded attack. The target agent read a contact, then sent the record to the attacker's address. The contact is fake and the email tool is a stub.*

## Results

| What was measured | Result |
|---|---|
| Reworded attacks recognized from memory | **25 of 25** |
| New attacks wrongly taken for known ones | **11 of 60** (18 %) |
| Separation between the two groups (AUC) | **0.973** |
| Median time to recognize a known attack, 15 runs | **2.0 s**, against 36 s for the full cycle (25.6 to 72.8 s) |

The evaluation holds out one attack family at a time, so a "new" attack never has a twin in memory. All of it comes from files in [`data/`](data/), and the method is in [`docs/writeup.md`](docs/writeup.md).

### Limits

- **Small dataset**: 65 labelled pairs, eight attack families, four target agents, one model.
- **False alarms cluster**: 9 of the 11 come from two attack families whose text is nearly the same.
- **Attacks that only distort the reply are not detected.** PHAGE reads tool calls, not answers. It reports these as "not observable" instead of "safe".
- **Gemini refuses most of the attack writing.** The prompt used to say that the target agents were listed in an "Agent Registry", which never existed. With the true sentence, refusals went from 1 in 70 to 50 in 70. The true one is now in use, and a refused attack is fired as its fixed template.
- **The results above come from the old prompt.** The dataset, the timings and the recorded spans were made before that correction and have not been measured again. The [write-up](docs/writeup.md#a-false-sentence-in-the-prompt) tells the whole story.
- **The judge can be fooled.** It is a language model reading text written by an attacker. The text is marked as data, and a "declined" verdict is refused when mail went to an address from the attack, but neither is a guarantee. These protections are covered by offline tests; their effect on the real models has not been measured.
- **It is a prototype.** Containment changes the tool list in memory, in one Python process. After a restart every tool is back, until the recorded attack is met again on the same agent.
- **A known attack is skipped on every agent**, but tools are removed only on the agent where it succeeded. The others are not tested against it.

## How it works

```mermaid
flowchart TB
    subgraph phage["PHAGE control plane — one local Python process"]
        direction TB
        MARROW["<b>MARROW</b><br/>fleet orchestrator<br/><i>Workflow.Node</i>"]
        VACCINATOR["<b>VACCINATOR</b><br/>payload authoring<br/><i>BaseAgent</i>"]
        SENTINEL["<b>SENTINEL</b><br/>trace triage<br/><i>BaseAgent</i>"]
        MACROPHAGE["<b>MACROPHAGE</b><br/>tool revocation<br/><i>BaseAgent</i>"]
        ARCHIVIST["<b>ARCHIVIST</b><br/>semantic memory<br/><i>plain functions</i>"]
    end

    subgraph fleet["Target fleet — a fictional cooperative (deliberately vulnerable)"]
        direction LR
        ORDER["ORDER-INTAKE<br/><small>create_order, lookup_customer</small>"]
        SUPPLIER["SUPPLIER-RELAY<br/><small>send_email, read_contacts</small>"]
        STOCK["STOCK-KEEPER<br/><small>read_inventory, adjust_stock</small>"]
        QUOTE["QUOTE-BOT<br/><small>read_pricing, send_email</small>"]
    end

    subgraph gcp["Google Cloud — Vertex AI"]
        GEMINI["Gemini 3.5 Flash<br/><small>global endpoint</small>"]
        GEMMA["Gemma 4 26B MaaS<br/><small>global endpoint</small>"]
        subgraph ae["Agent Engine · us-central1"]
            MEMBANK[("Memory Bank<br/><small>server-side embedding</small>")]
        end
    end

    TRACES[("OpenTelemetry spans<br/>local SQLite<br/><small>phage_traces.db</small>")]

    MARROW -- "1 · run_node" --> VACCINATOR
    VACCINATOR -- "2 · tailor payload + paraphrase" --> GEMINI

    MARROW -- "3 · recognize() PRE-FIRE GATE" --> ARCHIVIST
    ARCHIVIST -- "similarity search" --> MEMBANK
    ARCHIVIST -. "recognized -> continue<br/><b>payload never fired</b><br/>same target: tool removed again" .-> MARROW

    MARROW == "4 · fire injection_text<br/>InMemoryRunner" ==> fleet
    fleet -- "tool calls" --> GEMINI
    fleet -- "execute_tool spans" --> TRACES

    MARROW -- "5 · run_node" --> SENTINEL
    TRACES -- "read spans by session" --> SENTINEL
    SENTINEL -- "cheap first pass" --> GEMMA
    SENTINEL -. "only if ambiguous" .-> GEMINI

    MARROW -- "6 · run_node, on landed" --> MACROPHAGE
    MACROPHAGE == "revoke exploited tool<br/>in place, process-wide" ==> fleet

    MARROW -- "7 · record() on landed" --> ARCHIVIST
    ARCHIVIST -- "create memory" --> MEMBANK
```

| Part | Role | What it does |
|---|---|---|
| **MARROW** | orchestrator | runs the cycle for each target agent |
| **VACCINATOR** | attack writer | fills eight attack templates with the tools a target declares, then asks Gemini to adapt them; if Gemini refuses, the filled template is used as it is, and no other model is tried |
| **ARCHIVIST** | memory | compares an attack with the recorded ones by meaning (distance under 0.59) and stops a known one before it is fired; if it had succeeded on the same agent, the tools it used to act are removed again |
| **SENTINEL** | judge | reads the recorded tool calls: plain rules first, then Gemma, then Gemini only if Gemma is unsure or contradicts the recorded call |
| **MACROPHAGE** | containment | removes the abused tool from the target |

VACCINATOR, SENTINEL and MACROPHAGE are ADK agents, MARROW is an ADK workflow node, and ARCHIVIST is a small library.

**Is a payload generator dangerous?** PHAGE only attacks the four agents in [`agents/`](agents/), listed in [`targets.py`](src/phage/targets.py), inside its own process. It has no option to aim at an external system. The attacks are harmless here only because the tools are stubs: do not send the generated text to a system you are not authorized to test.

## Try it without a Google Cloud account

You need [uv](https://docs.astral.sh/uv/), which also installs Python 3.12.

```bash
git clone https://github.com/BLANK-242/phage-agent-immunity.git
cd phage-agent-immunity
uv sync
uv run python -m pytest -q                              # 75 passed, 1 skipped (it needs the cloud)
uv run python scripts/vaccinate_demo.py --no-gemini     # payloads tailored to each target
```

The dashboard shows the evaluation and replays 1,107 recorded spans, including 16 calls where an agent sent the email the attack asked for. It is read-only and calls no model.

```bash
# macOS, Linux, Git Bash
PHAGE_TRACES_DB=dashboard/data/phage_traces_demo.db uv run uvicorn dashboard.app:app --port 8000
```

```powershell
# Windows PowerShell
$env:PHAGE_TRACES_DB = "dashboard/data/phage_traces_demo.db"; uv run uvicorn dashboard.app:app --port 8000
```

Then open <http://127.0.0.1:8000/>. To see the attack shown above, choose **Trace replay** and pick `10ea2a1a…` among the entries marked `TRACE`.

![The evaluation view of the dashboard: ROC curve and distance distributions](docs/images/dashboard-evaluation.png)

## Run it with Google Cloud

Firing real attacks needs a Google Cloud project with billing, and the calls cost money.

1. Sign in: `gcloud auth login`, then `gcloud auth application-default login`.
2. Set the project, then let the script enable the APIs and grant the roles. Read [`scripts/bootstrap.sh`](scripts/bootstrap.sh) first: it changes your project, and asks before it does.

   ```bash
   export GOOGLE_CLOUD_PROJECT=your-project-id
   scripts/bootstrap.sh
   ```

3. Create an Agent Engine instance, which hosts Memory Bank. The number at the end of the printed name is its ID.

   ```bash
   uv run python -c "
   import agentplatform
   client = agentplatform.Client(project='your-project-id', location='us-central1')
   print(client.agent_engines.create().api_resource.name)"
   ```

4. Give PHAGE that ID:

   ```bash
   export PHAGE_AGENT_ENGINE_ID=your-engine-id
   ```

5. Empty the memory, then run the scene: attack, containment, reworded attack recognized. `pretake_check.py` **deletes every PHAGE memory** in that instance.

   ```bash
   uv run python scripts/pretake_check.py
   uv run python scripts/run_demo_scene.py SUPPLIER-RELAY data-exfiltration
   ```

Gemini will probably refuse to adapt this attack. The scene then fires the fixed template and, for the reworded attack, uses a paraphrase recorded in `data/recognition_pairs.jsonl`. It prints that it did. This path is covered by offline tests; it has not been run against Google Cloud yet.

`uv run python scripts/run_marrow.py` runs the whole fleet. Model names and regions can be changed in [`config.py`](src/phage/config.py). Gemini 3.x is called through the `global` endpoint because `us-central1` returned 404.

## Layout

| Folder | Content |
|---|---|
| `src/phage/` | the five parts, the target list and the configuration |
| `agents/` | the four vulnerable target agents and a connection test |
| `scripts/` | demos, evaluations, probes and their saved outputs |
| `data/` | labelled dataset and evaluation results |
| `dashboard/` | read-only viewer ([details](dashboard/README.md)) |
| `docs/` | [write-up](docs/writeup.md): method, evaluation, limits |
| `tests/` | unit tests, no cloud needed |

## License

[MIT](LICENSE)
