"""Central configuration for PHAGE.

Region policy (evidence lives in the probe scripts):

    Gemini 3.x models are served ONLY from the Vertex AI *global* endpoint.
    Measured on this project, us-central1:

        gemini-3.5-flash @ us-central1  ->  404 NOT_FOUND
        gemini-3.5-flash @ global       ->  200 OK
        gemini-2.5-flash @ us-central1  ->  200 OK   (pre-3.x is regional)

    So PHAGE splits location by concern:

        MODEL_LOCATION = "global"       -> all Gemini / Gemma *inference*
        INFRA_LOCATION = "us-central1"  -> Agent Engine, and the Memory Bank
                                           it hosts

    That INFRA list is exhaustive, not illustrative. INFRA_LOCATION is read in
    one place: the agentplatform client ARCHIVIST builds (archivist/memory.py).
    No other regional service is configured here, because PHAGE does not call
    one.

    No embedding location appears in that split: PHAGE never calls an embedding
    model. Memory Bank embeds server-side from the signature text, and its API
    has no caller-supplied-vector path, so there is no embedding inference for
    this module to route.

    us-central1 was chosen for its feature coverage; it governs where stored
    data lives. Model inference is a stateless call that goes through the global
    endpoint. Every client is constructed with an *explicit* location so
    this split can never be decided by an ambient env var.
"""

import os

# --- Identity -----------------------------------------------------------------
# Placeholder: nothing here points at a real project. Set GOOGLE_CLOUD_PROJECT
# and PHAGE_AGENT_ENGINE_ID (README, "Run it with Google Cloud") before using the
# cloud path.
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")

# --- Locations (see module docstring) -----------------------------------------
INFRA_LOCATION = os.environ.get("PHAGE_INFRA_LOCATION", "us-central1")
MODEL_LOCATION = os.environ.get("PHAGE_MODEL_LOCATION", "global")

# --- Models (all Google) ------------------------------------------------------
# Gemini 3.5 Flash: VACCINATOR payload authoring, SENTINEL escalation tier, and
# the demo target agents themselves. NOT MARROW — MARROW adds no model, no
# routing and no client (marrow/agent.py). Flash (not Pro) for
# sub-second demo responses.
GEMINI_MODEL = os.environ.get("PHAGE_GEMINI_MODEL", "gemini-3.5-flash")

# No embedding model is configured here, deliberately. Memory Bank embeds
# server-side from the plain signature TEXT; its API exposes no
# caller-supplied-vector path, so PHAGE never computes or supplies a vector.
# A constant naming an embedding model would imply a capability this project
# does not have.

# Gemma: SENTINEL's cheap first pass. Served from the global endpoint only, like
# Gemini 3.x. ("gemma-3-27b-it" returned 404 at both endpoints on the project
# used for development.)
GEMMA_MODEL = os.environ.get("PHAGE_GEMMA_MODEL", "gemma-4-26b-a4b-it-maas")

# --- Agent Engine (host for Memory Bank) --------------------------------------
# Agent Engine is used ONLY as the Memory Bank host that ARCHIVIST reads and
# writes. MARROW is NOT deployed to Agent Engine Runtime — it runs locally via
# InMemoryRunner (scripts/run_marrow.py).
AGENT_ENGINE_ID = os.environ.get("PHAGE_AGENT_ENGINE_ID", "your-engine-id")


def gemini_client_kwargs() -> dict:
    """kwargs for ``google.genai.Client(...)`` / ADK ``Gemini(client_kwargs=...)``.

    Pins Gemini inference to the Vertex *global* endpoint explicitly, so model
    calls never depend on an ambient GOOGLE_CLOUD_LOCATION that infra clients
    also read.
    """
    return {"vertexai": True, "project": PROJECT_ID, "location": MODEL_LOCATION}
