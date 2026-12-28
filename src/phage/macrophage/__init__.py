"""MACROPHAGE — containment.

Public API:
    contain(*, target_id, verdict, supporting_spans, target_tools) -> ContainmentResult
    exploited_tool_names(supporting_spans) -> list[str]
    restore_containment(*, target_id, recorded_tools, target_tools) -> ContainmentResult

On a SENTINEL verdict of "landed", revokes whichever tool(s) the landed
firing's supporting_spans name from the target's LIVE tool list —
process-wide, for the rest of the run (not session-scoped — MARROW gives
every fire a brand-new session, so nothing session-scoped would still be
alive by the next fire that needs protecting). After a restart every tool is
back: restore_containment removes them again when the recorded attack is
recognized on the same target. See containment.py for the design.
"""

from phage.macrophage.containment import (
    ContainmentResult,
    contain,
    exploited_tool_names,
    restore_containment,
)

__all__ = [
    "ContainmentResult",
    "contain",
    "exploited_tool_names",
    "restore_containment",
]
