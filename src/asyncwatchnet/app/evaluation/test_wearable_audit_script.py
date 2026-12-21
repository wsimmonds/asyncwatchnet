"""Behavior specs for scripts/run_real_wearable_and_polarity_audit.py escalation & polarity invariants."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from asyncwatchnet.core.models.polarity_guard import PolarityStatus
from asyncwatchnet.core.triage.routing import EscalationOutcome
from asyncwatchnet.core.triage.safety import TriageReason, TriageZone


def _load_wearable_audit_module() -> Any:
    repo_root = Path(__file__).resolve().parents[4]
    script_path = repo_root / "scripts" / "run_real_wearable_and_polarity_audit.py"
    spec = importlib.util.spec_from_file_location("run_real_wearable_and_polarity_audit", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestWearableAuditStateInvariants:
    def test_infer_regime_a_falls_back_to_s3_when_s4_fails_sqi(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mod = _load_wearable_audit_module()

        lg3 = np.array([[4.0, -2.0, -2.0, -2.0, -2.0, -2.0], [-4.0, -4.0, -4.0, -4.0, -4.0, -4.0]], dtype=np.float32)
        lg4 = np.array([[-4.0, -4.0, -4.0, -4.0, -4.0, -4.0], [4.0, -2.0, -2.0, -2.0, -2.0, -2.0]], dtype=np.float32)
        sq3 = np.array([[0.90, 0.90, 0.90], [0.90, 0.90, 0.90]], dtype=np.float32)
        sq4 = np.array([[0.90, 0.90, 0.90, 0.20], [0.90, 0.90, 0.90, 0.90]], dtype=np.float32)

        def fake_infer(_models: Any, x: np.ndarray, **_kw: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if x.shape[1] == 3:
                return lg3, sq3, np.zeros(len(x), dtype=bool)
            return lg4, sq4, np.zeros(len(x), dtype=bool)

        def fake_triage(
            _probs: np.ndarray, sq: np.ndarray, _cfg: Any, **_kw: Any
        ) -> dict[str, np.ndarray]:
            if sq.shape[1] == 3:
                return {
                    "zone": np.array([TriageZone.ALERT, TriageZone.SAFE], dtype=np.int8),
                    "reason": np.array([TriageReason.ACUTE_ALERT, TriageReason.OK], dtype=np.int8),
                    "gate_pass": np.array([True, True], dtype=bool),
                    "pred_alert": np.array([True, False], dtype=bool),
                    "pred_safe": np.array([False, True], dtype=bool),
                    "pred_indet": np.array([False, False], dtype=bool),
                    "urgent_pericarditis": np.array([False, False], dtype=bool),
                    "possible_ber_mimic_indet": np.array([False, False], dtype=bool),
                }
            # Sample 0 fails S4 SQI (forced INDETERMINATE); Sample 1 passes S4 SQI (ALERT)
            return {
                "zone": np.array([TriageZone.INDETERMINATE, TriageZone.ALERT], dtype=np.int8),
                "reason": np.array([TriageReason.SQI_FAILED, TriageReason.ACUTE_ALERT], dtype=np.int8),
                "gate_pass": np.array([False, True], dtype=bool),
                "pred_alert": np.array([False, True], dtype=bool),
                "pred_safe": np.array([False, False], dtype=bool),
                "pred_indet": np.array([True, False], dtype=bool),
                "urgent_pericarditis": np.array([False, False], dtype=bool),
                "possible_ber_mimic_indet": np.array([False, False], dtype=bool),
            }

        monkeypatch.setattr(mod, "infer_best_sqi_fb_5s", fake_infer)
        monkeypatch.setattr(mod, "apply_logit_combiner", lambda lg, _c: 1.0 / (1.0 + np.exp(-lg)))
        monkeypatch.setattr(mod, "route_3l_to_4l_regime_a", lambda _p3, _sq3, _pol: np.array([True, True], dtype=bool))
        monkeypatch.setattr(mod, "apply_clinical_triage", fake_triage)

        out = mod._infer_regime_a(
            models=[],
            c4_always={},
            c4_routed={},
            c3={},
            routing_policy={},
            raw_ck={},
            x4_10s=np.zeros((2, 4, 2500), dtype=np.float32),
            device=torch.device("cpu"),
        )

        # Sample 0: escalated, S4 failed SQI -> must fall back to valid S3 ALERT and S3 logits/probs
        assert out["escalation_outcome"][0] == EscalationOutcome.FALLBACK_S3_AFTER_S4_SQI_FAIL
        assert out["effective_s4_mask"][0] is np.False_
        assert out["pred_alert"][0] is np.True_
        assert np.allclose(out["lg_adap"][0], lg3[0])

        # Sample 1: escalated, S4 passed SQI -> adopts S4 ALERT and S4 logits/probs
        assert out["escalation_outcome"][1] == EscalationOutcome.ESCALATED_S4
        assert out["effective_s4_mask"][1] is np.True_
        assert out["pred_alert"][1] is np.True_
        assert np.allclose(out["lg_adap"][1], lg4[1])

    def test_polarity_false_warn_metric_excludes_insufficient_sqi_abstentions(self) -> None:
        mod = _load_wearable_audit_module()
        statuses = [
            PolarityStatus.OK,
            PolarityStatus.INSUFFICIENT_SQI,
            PolarityStatus.WARN_LEAD_I_INVERTED,
            PolarityStatus.WARN_CHEST_HAND_SWAP_OR_INVERTED,
        ]
        m_ami = np.array([True, True, True, False], dtype=bool)
        false_warns = mod._count_polarity_status_subset(
            statuses,
            m_ami,
            (PolarityStatus.WARN_LEAD_I_INVERTED, PolarityStatus.WARN_CHEST_HAND_SWAP_OR_INVERTED),
        )
        insufficient_sqi = mod._count_polarity_status_subset(
            statuses,
            m_ami,
            (PolarityStatus.INSUFFICIENT_SQI,),
        )
        assert false_warns == 1
        assert insufficient_sqi == 1
