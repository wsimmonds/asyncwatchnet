"""Best-SQI adaptive 2.5 s -> 5.0 s capture selection and motion burst synthesis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from ...core.models.clinical import (
    infer_ensemble_logits_and_sqi,
)
from ...core.signal.beats import (
    extract_base_beats_and_features_gpu,
)
from ...core.signal.dsp import (
    SEG_LEN_4LEAD,
)
from ...core.triage.safety import (
    SQI_PER_LEAD_FLOOR,
)


class CaptureOutcome(str, Enum):
    """Mutually exclusive outcome of Best-SQI 2.5 s -> 5.0 s adaptive capture."""

    PASSED_2_5S = "passed_2.5s"
    RESCUED_5_0S_PASSED = "rescued_5.0s_passed"
    FALLBACK_5_0S_STILL_FAILED = "fallback_5.0s_still_failed"
    FAILED_BOTH_KEPT_2_5S = "failed_both_kept_2.5s"



@dataclass(frozen=True)
class BestSQIFallbackConfig:
    """Single source of truth for Best-SQI 2.5 s -> 5.0 s fallback gating."""

    sqi_min_thr: float = 0.60
    sqi_mean_thr_4l: float = 0.82
    sqi_mean_thr_3l: float = 0.75
    min_lead_floor: float = SQI_PER_LEAD_FLOOR
    mean_improvement_margin: float = 0.02

    @classmethod
    def from_checkpoint(cls, raw_ck: Dict[str, Any]) -> BestSQIFallbackConfig:
        """Build fallback config from checkpoint metadata, preserving defaults for omitted keys."""
        return cls(
            sqi_min_thr=float(raw_ck.get("sqi_fallback_thr", cls.sqi_min_thr)),
            sqi_mean_thr_4l=float(raw_ck.get("sqi_fallback_mean_thr_4l", cls.sqi_mean_thr_4l)),
            sqi_mean_thr_3l=float(raw_ck.get("sqi_fallback_mean_thr_3l", cls.sqi_mean_thr_3l)),
            min_lead_floor=float(raw_ck.get("sqi_fallback_min_lead_floor", cls.min_lead_floor)),
            mean_improvement_margin=float(
                raw_ck.get("sqi_fallback_mean_improvement_margin", cls.mean_improvement_margin)
            ),
        )

    def mean_thr_for_leads(self, n_ch: int) -> float:
        return float(self.sqi_mean_thr_4l if n_ch == 4 else self.sqi_mean_thr_3l)



@torch.no_grad()
def select_best_sqi_windows_gpu(
    x_10s: np.ndarray,
    win_len: int,
    device: torch.device,
    stride: int = 250,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slide a `win_len` window across `(N, 3|4, 2500)` 10 s strips and pick the highest Beat-SQI slice per lead on GPU."""
    from ...core.signal.filters import (
        TRUNK_LPF_CUTOFF_HZ,
        TRUNK_LPF_TAPS,
        apply_linear_phase_fir_gpu,
        build_linear_phase_lpf_kernel,
    )

    n, n_ch, t_full = x_10s.shape
    assert n_ch in (3, 4), f"Expected 3 or 4 channels, got {n_ch}"
    starts = list(range(0, max(t_full - win_len, 0) + 1, stride))
    if not starts or starts[-1] != max(t_full - win_len, 0):
        starts.append(max(t_full - win_len, 0))

    lpf_kern = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS).to(device)
    best_sqi = np.full((n, n_ch), -1.0, dtype=np.float32)
    best_start = np.zeros((n, n_ch), dtype=np.int64)

    for s in starts:
        sqi_s = np.empty((n, n_ch), dtype=np.float32)
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(x_10s[i : i + batch_size, :, s : s + win_len], dtype=np.float32)).to(device)
            if n_ch == 3:
                xb = torch.cat([xb, torch.zeros_like(xb[:, :1, :])], dim=1)
                hlb = torch.zeros((xb.shape[0],), dtype=torch.float32, device=device)
            else:
                hlb = torch.ones((xb.shape[0],), dtype=torch.float32, device=device)
            xb = xb - xb.mean(dim=-1, keepdim=True)
            xb = apply_linear_phase_fir_gpu(xb, lpf_kern)
            xb = xb - xb.mean(dim=-1, keepdim=True)
            _, lsqi, _ = extract_base_beats_and_features_gpu(xb, has_lead4=hlb)
            sqi_s[i : i + batch_size] = lsqi[:, :n_ch].float().cpu().numpy()
        better = sqi_s > best_sqi
        best_sqi = np.where(better, sqi_s, best_sqi)
        best_start = np.where(better, int(s), best_start)

    out = np.empty((n, n_ch, win_len), dtype=np.float32)
    for i in range(n):
        for c in range(n_ch):
            st = int(best_start[i, c])
            out[i, c] = x_10s[i, c, st : st + win_len]
    return out, best_sqi



@torch.no_grad()
def infer_best_sqi_fb_5s_with_outcomes(
    models: Any,
    x_10s: np.ndarray,
    device: torch.device,
    sqi_min_thr: float = 0.60,
    sqi_mean_thr_4l: float = 0.82,
    sqi_mean_thr_3l: float = 0.75,
    batch_size: int = 512,
    chunk_size: int = 4096,
    config: Optional[BestSQIFallbackConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Production Best-SQI capture (`best_sqi_2.5s_fb_5s`) returning `(logits, sqi, used_5s, outcomes)`."""
    cfg = config or BestSQIFallbackConfig(
        sqi_min_thr=sqi_min_thr,
        sqi_mean_thr_4l=sqi_mean_thr_4l,
        sqi_mean_thr_3l=sqi_mean_thr_3l,
    )
    n, n_ch, _ = x_10s.shape
    n_h = int(getattr(models[0], "n_heads", 6)) if models else 6
    if n == 0:
        return (
            np.zeros((0, n_h), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=bool),
            np.empty((0,), dtype=object),
        )
    mean_thr = cfg.mean_thr_for_leads(n_ch)
    lg_out = np.empty((n, n_h), dtype=np.float32)
    sq_out = np.empty((n, 4), dtype=np.float32)
    used_5s = np.zeros((n,), dtype=bool)
    outcomes = np.empty((n,), dtype=object)
    outcomes[:] = CaptureOutcome.PASSED_2_5S

    for st in range(0, n, chunk_size):
        ed = min(st + chunk_size, n)
        xc = x_10s[st:ed]
        seg25, _ = select_best_sqi_windows_gpu(xc, SEG_LEN_4LEAD, device=device, stride=250, batch_size=batch_size)
        lg25, sq25 = infer_ensemble_logits_and_sqi(models, seg25, device=device, batch_size=batch_size)
        min_sq25 = sq25[:, :n_ch].min(axis=1)
        mean_sq25 = sq25[:, :n_ch].mean(axis=1)
        pass25 = (min_sq25 >= cfg.sqi_min_thr) & (mean_sq25 >= mean_thr)
        need_5s = np.flatnonzero(~pass25)
        if len(need_5s) > 0:
            outcomes[st + need_5s] = CaptureOutcome.FAILED_BOTH_KEPT_2_5S
            seg50, _ = select_best_sqi_windows_gpu(xc[need_5s], 1248, device=device, stride=250, batch_size=batch_size)
            lg50, sq50 = infer_ensemble_logits_and_sqi(models, seg50, device=device, batch_size=batch_size)
            min_sq50 = sq50[:, :n_ch].min(axis=1)
            mean_sq50 = sq50[:, :n_ch].mean(axis=1)
            pass50 = (min_sq50 >= cfg.sqi_min_thr) & (mean_sq50 >= mean_thr)
            min_25_need = min_sq25[need_5s]
            mean_25_need = mean_sq25[need_5s]
            better = (
                pass50
                | (min_sq50 > min_25_need)
                | (
                    (min_sq50 >= cfg.min_lead_floor)
                    & (min_sq50 >= min_25_need)
                    & (mean_sq50 > mean_25_need + cfg.mean_improvement_margin)
                )
            )
            upd = need_5s[better]
            if len(upd) > 0:
                lg25[upd] = lg50[better]
                sq25[upd] = sq50[better]
                used_5s[st + upd] = True
                passed_upd = need_5s[better & pass50]
                still_failed_upd = need_5s[better & (~pass50)]
                if len(passed_upd) > 0:
                    outcomes[st + passed_upd] = CaptureOutcome.RESCUED_5_0S_PASSED
                if len(still_failed_upd) > 0:
                    outcomes[st + still_failed_upd] = CaptureOutcome.FALLBACK_5_0S_STILL_FAILED
        lg_out[st:ed] = lg25
        sq_out[st:ed] = sq25
    return lg_out, sq_out, used_5s, outcomes



@torch.no_grad()
def infer_best_sqi_fb_5s(
    models: Any,
    x_10s: np.ndarray,
    device: torch.device,
    sqi_min_thr: float = 0.60,
    sqi_mean_thr_4l: float = 0.82,
    sqi_mean_thr_3l: float = 0.75,
    batch_size: int = 512,
    chunk_size: int = 4096,
    config: Optional[BestSQIFallbackConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Production Best-SQI capture (`best_sqi_2.5s_fb_5s`): cleanest 2.5 s per lead, K-scaled SQI-gated fallback to 5.0 s."""
    lg_out, sq_out, used_5s, _ = infer_best_sqi_fb_5s_with_outcomes(
        models,
        x_10s,
        device=device,
        sqi_min_thr=sqi_min_thr,
        sqi_mean_thr_4l=sqi_mean_thr_4l,
        sqi_mean_thr_3l=sqi_mean_thr_3l,
        batch_size=batch_size,
        chunk_size=chunk_size,
        config=config,
    )
    return lg_out, sq_out, used_5s



def _inject_intermittent_motion_burst(
    x4_10s: np.ndarray,
    nstdb: Dict[str, np.ndarray],
    burst_len: int = 750,  # 3.0 s burst of 0 dB electrode motion inside each 10 s lead
    snr_db: float = 0.0,
    seed: int = 40499,
) -> np.ndarray:
    """Inject one realistic 3.0 s burst of 0 dB real MIT-BIH NSTDB electrode-motion noise at a random time per lead."""
    rng = np.random.default_rng(seed)
    out = x4_10s.copy()
    em, ma = nstdb["em"], nstdb["ma"]
    max_n = em.shape[1] - burst_len - 1
    n, n_ch, t_full = out.shape
    max_b = t_full - burst_len
    for i in range(n):
        sig_pow = float(np.mean(out[i] ** 2)) + 1e-8
        t_std = float(np.sqrt(sig_pow / (10.0 ** (snr_db / 10.0))))
        for c in range(n_ch):
            b_st = int(rng.integers(0, max_b + 1))
            s1, s2 = int(rng.integers(0, max_n)), int(rng.integers(0, max_n))
            ns = 0.70 * em[c & 1, s1 : s1 + burst_len] + 0.30 * ma[c & 1, s2 : s2 + burst_len]
            ns = (ns - float(ns.mean())) / (float(ns.std()) + 1e-6)
            out[i, c, b_st : b_st + burst_len] += t_std * ns
    return out

