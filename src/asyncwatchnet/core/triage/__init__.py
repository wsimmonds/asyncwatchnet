"""Pure conformal calibration, clinical safety gates, and adaptive 3->4-lead routing."""

from .routing import EscalationOutcome, merge_s3_s4_escalation
from .safety import TriageReason, TriageZone, VetoMode, resolve_veto_mode

__all__ = [
    "EscalationOutcome",
    "TriageReason",
    "TriageZone",
    "VetoMode",
    "merge_s3_s4_escalation",
    "resolve_veto_mode",
]
