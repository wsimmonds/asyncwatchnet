"""Tests for Best-SQI fallback config and adaptive 2.5 s -> 5.0 s capture outcomes."""

from __future__ import annotations

import numpy as np
import pytest
import torch


def test_best_sqi_fallback_config_is_frozen_and_scales_by_lead_count() -> None:
    from dataclasses import FrozenInstanceError

    from asyncwatchnet.app.calibration.capture import BestSQIFallbackConfig
    from asyncwatchnet.core.triage.safety import SQI_PER_LEAD_FLOOR

    cfg = BestSQIFallbackConfig()

    assert cfg.sqi_min_thr == 0.60
    assert cfg.sqi_mean_thr_4l == 0.82
    assert cfg.sqi_mean_thr_3l == 0.75
    assert cfg.min_lead_floor == SQI_PER_LEAD_FLOOR
    assert cfg.mean_thr_for_leads(4) == 0.82
    assert cfg.mean_thr_for_leads(3) == 0.75
    with pytest.raises(FrozenInstanceError):
        cfg.sqi_min_thr = 0.50  # type: ignore[misc]



def test_best_sqi_fallback_rejects_worst_lead_degradation_and_classifies_outcomes(monkeypatch) -> None:
    import asyncwatchnet.app.calibration.capture as val_mod
    from asyncwatchnet.app.calibration.capture import (
        BestSQIFallbackConfig,
        CaptureOutcome,
        infer_best_sqi_fb_5s,
        infer_best_sqi_fb_5s_with_outcomes,
    )

    x_10s = np.zeros((4, 4, 2500), dtype=np.float32)

    def _fake_select(x_in: np.ndarray, win_len: int, device: torch.device, stride: int = 250, batch_size: int = 512):
        del device, stride, batch_size
        return np.zeros((len(x_in), x_in.shape[1], win_len), dtype=np.float32), np.zeros((len(x_in), x_in.shape[1]), dtype=np.float32)

    sq25 = np.array(
        [
            [0.70, 0.95, 0.95, 0.95],  # Row 0: passes 2.5s gate (min=0.70, mean=0.8875)
            [0.50, 0.75, 0.75, 0.80],  # Row 1: fails 2.5s; 5.0s passes gate -> RESCUED
            [0.58, 0.72, 0.75, 0.83],  # Row 2: fails 2.5s; 5.0s degrades min to 0.56 -> REJECTED
            [0.57, 0.72, 0.75, 0.84],  # Row 3: fails 2.5s; 5.0s keeps min=0.57 >= floor & raises mean > +0.02 -> RESCUED
        ],
        dtype=np.float32,
    )
    sq50_need = np.array(
        [
            [0.65, 0.92, 0.92, 0.92],  # Row 1 -> pass50=True
            [0.56, 0.88, 0.88, 0.88],  # Row 2 -> min drops 0.58 -> 0.56 (must reject despite mean jump)
            [0.57, 0.84, 0.84, 0.85],  # Row 3 -> min preserved at 0.57 >= 0.55 & mean jumps 0.72 -> 0.775
        ],
        dtype=np.float32,
    )
    lg25 = np.full((4, 6), 1.0, dtype=np.float32)
    lg50_need = np.full((3, 6), 5.0, dtype=np.float32)

    def _fake_infer(models, seg: np.ndarray, device: torch.device, batch_size: int = 512):
        del models, device, batch_size
        if seg.shape[-1] == 624:
            return lg25.copy(), sq25.copy()
        return lg50_need.copy(), sq50_need.copy()

    monkeypatch.setattr(val_mod, "select_best_sqi_windows_gpu", _fake_select)
    monkeypatch.setattr(val_mod, "infer_ensemble_logits_and_sqi", _fake_infer)

    cfg = BestSQIFallbackConfig(sqi_min_thr=0.60, sqi_mean_thr_4l=0.82, sqi_mean_thr_3l=0.75)
    lg_out, sq_out, used_5s, outcomes = infer_best_sqi_fb_5s_with_outcomes(
        models=[], x_10s=x_10s, device=torch.device("cpu"), config=cfg
    )
    lg_compat, sq_compat, used_compat = infer_best_sqi_fb_5s(
        models=[], x_10s=x_10s, device=torch.device("cpu"), config=cfg
    )

    assert used_5s.tolist() == [False, True, False, True]
    assert outcomes.tolist() == [
        CaptureOutcome.PASSED_2_5S,
        CaptureOutcome.RESCUED_5_0S_PASSED,
        CaptureOutcome.FAILED_BOTH_KEPT_2_5S,
        CaptureOutcome.FALLBACK_5_0S_STILL_FAILED,
    ]
    assert np.allclose(lg_out[0], 1.0) and np.allclose(lg_out[1], 5.0)
    assert np.allclose(lg_out[2], 1.0) and np.allclose(lg_out[3], 5.0)
    assert np.allclose(sq_out[2], sq25[2])
    assert np.allclose(lg_compat, lg_out) and np.allclose(sq_compat, sq_out) and np.array_equal(used_compat, used_5s)



def test_best_sqi_fallback_config_from_checkpoint_uses_overrides_and_defaults() -> None:
    from asyncwatchnet.app.calibration.capture import BestSQIFallbackConfig
    from asyncwatchnet.core.triage.safety import SQI_PER_LEAD_FLOOR

    cfg_default = BestSQIFallbackConfig.from_checkpoint({})
    cfg_custom = BestSQIFallbackConfig.from_checkpoint(
        {
            "sqi_fallback_thr": 0.65,
            "sqi_fallback_mean_thr_4l": 0.85,
            "sqi_fallback_mean_thr_3l": 0.78,
            "sqi_fallback_min_lead_floor": 0.58,
            "sqi_fallback_mean_improvement_margin": 0.03,
        }
    )

    assert cfg_default == BestSQIFallbackConfig()
    assert cfg_default.min_lead_floor == SQI_PER_LEAD_FLOOR
    assert cfg_custom.sqi_min_thr == 0.65
    assert cfg_custom.sqi_mean_thr_4l == 0.85
    assert cfg_custom.sqi_mean_thr_3l == 0.78
    assert cfg_custom.min_lead_floor == 0.58
    assert cfg_custom.mean_improvement_margin == 0.03

