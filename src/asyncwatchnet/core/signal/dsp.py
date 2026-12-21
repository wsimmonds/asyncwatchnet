"""Biophysical lead derivation, Beat-Consistency SQI, ambulatory noise mixing, and smartwatch Bode estimation."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch

FS = 250
SEG_LEN = 832
SEG_LEN_4LEAD = 624  # 2.496 s per lead: 4 * 624 = 2,496 <= 2,500 (strictly disjoint 4-scan windows, /16 clean)
FULL_LEN = 2500
SQI_PER_LEAD_FLOOR = 0.55
SQI_MID = 0.85


def derive_bipolar_chest_leads(x5: np.ndarray) -> np.ndarray:
    """Derive exact two-electrode bipolar watch leads [I, III, CR1, CR2, CR3, CL2] from [I, III, V1, V2, V3] in mV.

    By Einthoven's relations relative to Wilson's central terminal:
      CR_k = V_k + (2*I + III) / 3   (rear crystal + on chest, right finger - on crown)
      CL_k = V_k - (I - III) / 3     (rear crystal + on chest, left-arm reference -)
    """
    wct_ra = (2.0 * x5[:, 0, :] + x5[:, 1, :]) / 3.0
    wct_la = -(x5[:, 0, :] - x5[:, 1, :]) / 3.0
    return np.stack(
        [
            x5[:, 0, :],           # 0: Lead I
            x5[:, 1, :],           # 1: Lead III
            x5[:, 2, :] + wct_ra,  # 2: CR1 (medial chest drift)
            x5[:, 3, :] + wct_ra,  # 3: CR2 (primary smartwatch V2 position)
            x5[:, 4, :] + wct_ra,  # 4: CR3 (lateral chest drift)
            x5[:, 3, :] + wct_la,  # 5: CL2 (left-arm crown reference)
        ],
        axis=1,
    ).astype(np.float32)


def derive_bipolar_8lead_chest(x8: np.ndarray) -> np.ndarray:
    """Derive exact bipolar watch leads `[I, III, CR1, CR2, CR3, CR4, CR5, CR6]` from `[I, III, V1..V6]` in mV.

    Uses exact Wilson-to-RA transformation `CR_k = V_k + (2*I + III) / 3`.
    """
    wct_ra = (2.0 * x8[:, 0, :] + x8[:, 1, :]) / 3.0
    return np.stack(
        [
            x8[:, 0, :],           # 0: Lead I
            x8[:, 1, :],           # 1: Lead III
            x8[:, 2, :] + wct_ra,  # 2: CR1
            x8[:, 3, :] + wct_ra,  # 3: CR2 (Position 3 canonical anterior chest)
            x8[:, 4, :] + wct_ra,  # 4: CR3
            x8[:, 5, :] + wct_ra,  # 5: CR4 (Position 4 canonical apical-lateral chest)
            x8[:, 6, :] + wct_ra,  # 6: CR5
            x8[:, 7, :] + wct_ra,  # 7: CR6
        ],
        axis=1,
    ).astype(np.float32)


def slice_sequential_windows(x3_full: np.ndarray) -> np.ndarray:
    """Slice 10 s 250 Hz 3-lead strips into strictly disjoint 3.33 s (832-sample) sequential windows."""
    return np.stack(
        [
            x3_full[:, 0, 0:SEG_LEN],
            x3_full[:, 1, SEG_LEN : 2 * SEG_LEN],
            x3_full[:, 2, 2 * SEG_LEN : 3 * SEG_LEN],
        ],
        axis=1,
    ).astype(np.float32)


def slice_sequential_4lead_windows(x4_full: np.ndarray, seg_len: int = SEG_LEN_4LEAD) -> np.ndarray:
    """Slice 10 s 250 Hz 4-lead `[I, III, CR2, CR4]` strips into strictly disjoint `4 x 2.50 s` (`624`-sample) windows."""
    return np.stack(
        [
            x4_full[:, 0, 0:seg_len],
            x4_full[:, 1, seg_len : 2 * seg_len],
            x4_full[:, 2, 2 * seg_len : 3 * seg_len],
            x4_full[:, 3, 3 * seg_len : 4 * seg_len],
        ],
        axis=1,
    ).astype(np.float32)


def mix_nstdb_noise(
    x_batch: np.ndarray,
    snr_db: Optional[float],
    rng: np.random.Generator,
    nstdb: Dict[str, np.ndarray],
) -> np.ndarray:
    """Mix real MIT-BIH NSTDB ambulatory noise (55% electrode motion, 30% muscle, 15% baseline wander) at target SNR."""
    if snr_db is None or snr_db > 50:
        return x_batch.copy()
    out = x_batch.copy()
    bsz, n_ch, t_len = out.shape
    em, ma, bw = nstdb["em"], nstdb["ma"], nstdb["bw"]
    max_start = em.shape[1] - t_len - 1
    for i in range(bsz):
        sig_pow = float(np.mean(out[i] ** 2)) + 1e-8
        target_std = math.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)))
        for c in range(n_ch):
            s1, s2, s3 = rng.integers(0, max_start, size=3)
            n_sig = 0.55 * em[c & 1, s1 : s1 + t_len] + 0.30 * ma[c & 1, s2 : s2 + t_len] + 0.15 * bw[c & 1, s3 : s3 + t_len]
            n_sig = n_sig / (float(np.std(n_sig)) + 1e-6)
            out[i, c] += target_std * n_sig
    return out


def beat_consistency_sqi_3seg(sig_1d: np.ndarray) -> float:
    """Orphanidou Beat-Consistency SQI on a 3.33 s (832-sample, 250 Hz) single-lead segment."""
    s = sig_1d[::2]  # 125 Hz
    c = s - np.convolve(s, np.ones(75, dtype=np.float32) / 75.0, mode="same")
    t_len = len(c)
    en = np.convolve((c[2:] - c[:-2]) ** 2, np.ones(5) / 5.0, mode="same")
    thr = max(0.30 * float(np.percentile(en, 96)), 1e-5)
    peaks, t = [], 30
    while t < t_len - 55:
        if en[t] > thr:
            best = t + int(np.argmax(en[t : min(t + 22, t_len - 50)]))
            lo, hi = max(25, best - 5), min(t_len - 48, best + 6)
            r_t = lo + int(np.argmax(np.abs(c[lo:hi])))
            peaks.append(r_t)
            t = r_t + 44
        else:
            t += 1
    if len(peaks) < 2:
        return 0.0
    beats = np.stack([c[p - 25 : p + 48] for p in peaks], axis=0)
    med = np.median(beats, axis=0)
    m0 = med - med.mean()
    mn = float(np.linalg.norm(m0)) + 1e-6
    corrs = [
        float(np.clip(np.dot(m0, b - b.mean()) / (mn * (float(np.linalg.norm(b - b.mean())) + 1e-6)), -1.0, 1.0))
        for b in beats
    ]
    return float(np.clip(np.mean(corrs), 0.0, 1.0))


def beat_consistency_sqi_10s(sig_1d: np.ndarray) -> float:
    """Orphanidou Beat-Consistency SQI on a 10 s (2,500-sample, 250 Hz) single-lead segment."""
    s = sig_1d[::2]
    c = s - np.convolve(s, np.ones(75, dtype=np.float32) / 75.0, mode="same")
    t_len = len(c)
    en = np.convolve((c[2:] - c[:-2]) ** 2, np.ones(5) / 5.0, mode="same")
    thr = max(0.30 * float(np.percentile(en, 97)), 1e-5)
    peaks, t = [], 35
    while t < t_len - 65:
        if en[t] > thr:
            best = t + int(np.argmax(en[t : min(t + 25, t_len - 60)]))
            lo, hi = max(30, best - 5), min(t_len - 56, best + 6)
            r_t = lo + int(np.argmax(np.abs(c[lo:hi])))
            peaks.append(r_t)
            t = r_t + 46
        else:
            t += 1
    if len(peaks) < 3:
        return 0.0
    beats = np.stack([c[p - 30 : p + 55] for p in peaks], axis=0)
    med = np.median(beats, axis=0)
    m0 = med - med.mean()
    mn = float(np.linalg.norm(m0)) + 1e-6
    corrs = [
        float(np.clip(np.dot(m0, b - b.mean()) / (mn * (float(np.linalg.norm(b - b.mean())) + 1e-6)), -1.0, 1.0))
        for b in beats
    ]
    return float(np.clip(np.mean(corrs), 0.0, 1.0))


def compute_strip_sqis(x_arr: np.ndarray, agg: str = "mean", desc: str | None = None) -> np.ndarray:
    """Compute strip-level Beat-Consistency SQI across all channels (`3` or `4` leads; auto-detects short vs 10 s window)."""
    agg_fn = np.mean if agg == "mean" else np.min
    lead_fn = beat_consistency_sqi_3seg if x_arr.shape[-1] <= 1000 else beat_consistency_sqi_10s
    n_tot, n_ch = len(x_arr), int(x_arr.shape[1])
    out = np.empty(n_tot, dtype=np.float32)
    for i in range(n_tot):
        out[i] = float(agg_fn([lead_fn(x_arr[i, c]) for c in range(n_ch)]))
    return out








def apply_transfer_function(x_arr: np.ndarray, f_grid: np.ndarray, h_vec: np.ndarray) -> np.ndarray:
    """Filter multi-lead windows `(N, C, T)` in the frequency domain using an empirical magnitude transfer function |H(f)|."""
    t_len = x_arr.shape[-1]
    x_freqs = np.fft.rfftfreq(t_len, d=1.0 / FS)
    h_int = np.interp(x_freqs, f_grid, h_vec)
    h_int[0] = 0.0
    return np.fft.irfft(np.fft.rfft(x_arr, axis=-1) * h_int[None, None, :], n=t_len, axis=-1).astype(np.float32)


def compute_canonical_watch_equalizer(
    f_grid: np.ndarray,
    h_watch: np.ndarray,
    reg_lambda: float = 0.08,
    max_gain: float = 2.5,
    f_low_hz: float = 0.45,
    f_high_hz: float = 40.0,
) -> np.ndarray:
    """Compute a bounded, passband-exact regularized Wiener equalizer `E(f)` mapping a watch `|H_watch(f)|` to canonical ECG.

    Properties:
      - Exact unity gain (`E(f) ≈ 1.0`) wherever `|H_watch(f)| == 1.0` inside `[f_low_hz, f_high_hz]` (no distortion on clean refs).
      - Restores ST-band attenuation (`0.45-2.0 Hz`) back toward `1.0` for watches with aggressive analog/digital HPFs.
      - Strictly zero at DC (`0 Hz`) and smoothly gain-capped at `max_gain` so stopband/EMG noise never blows up.
    """
    fg = np.asarray(f_grid, dtype=np.float64)
    hw = np.clip(np.asarray(h_watch, dtype=np.float64), 0.0, 2.0)

    # Smooth diagnostic target passband (raised-cosine skirts at 0.05..f_low_hz and f_high_hz..55 Hz)
    h_target = np.ones_like(fg, dtype=np.float64)
    low_ramp = (fg > 0.05) & (fg < f_low_hz)
    h_target[fg <= 0.05] = 0.0
    h_target[low_ramp] = 0.5 * (1.0 - np.cos(np.pi * (fg[low_ramp] - 0.05) / max(f_low_hz - 0.05, 1e-6)))
    hi_end = max(f_high_hz + 15.0, f_high_hz + 1.0)
    hi_ramp = (fg > f_high_hz) & (fg < hi_end)
    h_target[hi_ramp] = 0.5 * (1.0 + np.cos(np.pi * (fg[hi_ramp] - f_high_hz) / (hi_end - f_high_hz)))
    h_target[fg >= hi_end] = 0.0

    # Deviation-adaptive Wiener regularization: zero damping when hw == 1.0, stronger damping in deep stopband
    dev = 1.0 - np.clip(hw, 0.0, 1.0)
    denom = hw * hw + float(reg_lambda) * (dev * dev) + 1e-6
    e_vec = h_target * (hw / denom)
    e_vec = np.clip(e_vec, 0.0, float(max_gain))
    e_vec[fg <= 0.05] = 0.0
    return e_vec.astype(np.float64)




def x8_to_bipolar8_fp16(x5: np.ndarray, x_lat3: np.ndarray) -> np.ndarray:
    """Pack `[I, III, V1..V3]` + `[V4..V6]` into contiguous `(N, 8, 2500)` fp16 `[I, III, CR1..CR6]`."""
    x5_f = np.asarray(x5, dtype=np.float32)
    xl_f = np.asarray(x_lat3, dtype=np.float32)
    wct_ra = (2.0 * x5_f[:, 0, :] + x5_f[:, 1, :]) / 3.0
    out = np.empty((len(x5_f), 8, x5_f.shape[-1]), dtype=np.float16)
    out[:, 0, :] = x5_f[:, 0, :].astype(np.float16)
    out[:, 1, :] = x5_f[:, 1, :].astype(np.float16)
    out[:, 2, :] = (x5_f[:, 2, :] + wct_ra).astype(np.float16)
    out[:, 3, :] = (x5_f[:, 3, :] + wct_ra).astype(np.float16)
    out[:, 4, :] = (x5_f[:, 4, :] + wct_ra).astype(np.float16)
    out[:, 5, :] = (xl_f[:, 0, :] + wct_ra).astype(np.float16)
    out[:, 6, :] = (xl_f[:, 1, :] + wct_ra).astype(np.float16)
    out[:, 7, :] = (xl_f[:, 2, :] + wct_ra).astype(np.float16)
    return out


def pad_3lead_to_4lead(x3: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert `(N, 3, T)` 3-scan strips into `(x4=(N, 4, T), has_lead4=zeros(N, bool))` for 3-scan mode."""
    n, _, t_len = x3.shape
    x4 = np.zeros((n, 4, t_len), dtype=np.float32)
    x4[:, :3, :] = np.asarray(x3, dtype=np.float32)
    return x4, np.zeros(n, dtype=bool)


def reconstruct_simultaneous_12lead_from_bip8(bip8: torch.Tensor) -> torch.Tensor:
    """Exact algebraic inversion of `bip8` (`[I, III, CR1..CR6]`) -> simultaneous 12-lead `[I, II, III, aVR, aVL, aVF, V1..V6]`.

    Since `CR_k = V_k + (2*I + III)/3` when evaluated at simultaneous timestamps `t`, subtracting `WCT_RA = (2*I + III)/3`
    on the un-sliced 10 s hospital tensor recovers exact `V1..V6` alongside exact `II, aVR, aVL, aVF` (`0.0 uV` error).
    """
    lead_i = bip8[:, 0, :]
    lead_iii = bip8[:, 1, :]
    lead_ii = lead_i + lead_iii
    avr = -0.5 * (lead_i + lead_ii)
    avl = lead_i - 0.5 * lead_ii
    avf = lead_ii - 0.5 * lead_i
    wct_ra = (2.0 * lead_i + lead_iii) / 3.0
    v1_to_v6 = bip8[:, 2:8, :] - wct_ra.unsqueeze(1)
    frontal6 = torch.stack([lead_i, lead_ii, lead_iii, avr, avl, avf], dim=1)
    return torch.cat([frontal6, v1_to_v6], dim=1)


def slice_disjoint_klead_windows_np(bip_k_10s: np.ndarray, seg_len: int = SEG_LEN_4LEAD) -> np.ndarray:
    """Slice `(N, K, 2500)` into `K` sequential `seg_len` (`2.50 s`) windows evenly staggered across `[0, 10.0 s]`."""
    n, k, t_full = bip_k_10s.shape
    out = np.empty((n, k, seg_len), dtype=np.float32)
    max_st = max(t_full - seg_len, 0)
    for c in range(k):
        st = 0 if k == 1 else int(round(c * max_st / float(k - 1)))
        out[:, c, :] = bip_k_10s[:, c, st : st + seg_len]
    return out


def inject_controlled_interlead_hr_shift(
    x4_10s: np.ndarray,
    delta_hr_bpm: float,
    nominal_hr_bpm: float = 72.0,
) -> np.ndarray:
    """Time-stretch thoracic channels (`CR2, CR4`) relative to limb channels (`I, III`) by `(HR_0 + dHR) / HR_0`.

    Directly tests asynchronous WCT subtraction degradation under controlled `+-10, +-20, +-30 bpm` heart-rate drift
    between limb acquisition (`t0`) and precordial acquisition (`t1`).
    """
    if abs(float(delta_hr_bpm)) < 1e-6:
        return x4_10s.copy()
    x = np.asarray(x4_10s, dtype=np.float32).copy()
    ratio = max((float(nominal_hr_bpm) + float(delta_hr_bpm)) / float(nominal_hr_bpm), 0.55)
    n, _, t_len = x.shape
    base = np.arange(t_len, dtype=np.float64)
    center = 0.5 * (t_len - 1)
    src = center + (base - center) * ratio
    src = np.where(src < 0.0, -src, src)
    src = np.where(src > float(t_len - 1), 2.0 * float(t_len - 1) - src, src)
    src = np.clip(src, 0.0, float(t_len - 1))
    for i in range(n):
        for c in (2, 3):
            sig = np.interp(src, base, x[i, c].astype(np.float64))
            x[i, c] = (sig - np.mean(sig)).astype(np.float32)
    return x


def apply_inter_lead_physiological_drift(
    x4_10s: np.ndarray,
    rr_stretch_max: float = 0.08,
    resp_amp_mod_max: float = 0.18,
    gain_jitter_max: float = 0.12,
    wander_mv_max: float = 0.08,
    seed: int = 20261218,
) -> np.ndarray:
    """Apply independent per-lead RR/time-base stretch, respiratory amplitude modulation, gain, and baseline wander.

    Simulates 45-90 seconds of human watch repositioning between sequential leads (changing heart rate, respiratory
    depth/axis, posture amplitude, and skin-contact wander independently across Leads I, III, CR2, and CR4).
    """
    x = np.asarray(x4_10s, dtype=np.float32)
    n, n_ch, t_len = x.shape
    out = np.empty_like(x)
    rng = np.random.default_rng(seed)
    t_sec = np.arange(t_len, dtype=np.float64) / float(FS)
    base_idx = np.arange(t_len, dtype=np.float64)
    center = 0.5 * (t_len - 1)

    for i in range(n):
        for c in range(n_ch):
            # 1. Independent RR/time-base stretch around window center (smooth reflection at boundaries, zero flatline edges)
            scale_t = 1.0 + float(rng.uniform(-rr_stretch_max, rr_stretch_max))
            src_idx = center + (base_idx - center) * scale_t
            src_idx = np.where(src_idx < 0.0, -src_idx, src_idx)
            src_idx = np.where(src_idx > float(t_len - 1), 2.0 * float(t_len - 1) - src_idx, src_idx)
            src_idx = np.clip(src_idx, 0.0, float(t_len - 1))
            sig = np.interp(src_idx, base_idx, x[i, c].astype(np.float64))

            # 2. Independent respiratory amplitude modulation (0.18-0.34 Hz, random phase)
            f_resp = float(rng.uniform(0.18, 0.34))
            phi_resp = float(rng.uniform(0.0, 2.0 * math.pi))
            amp_resp = float(rng.uniform(0.0, resp_amp_mod_max))
            sig = sig * (1.0 + amp_resp * np.sin(2.0 * math.pi * f_resp * t_sec + phi_resp))

            # 3. Independent posture contact gain + low-frequency baseline/ST-slope wander
            gain = 1.0 + float(rng.uniform(-gain_jitter_max, gain_jitter_max))
            f_bw = float(rng.uniform(0.15, 0.45))
            phi_bw = float(rng.uniform(0.0, 2.0 * math.pi))
            amp_bw = float(rng.uniform(0.0, wander_mv_max))
            sig = sig * gain + amp_bw * np.sin(2.0 * math.pi * f_bw * t_sec + phi_bw)
            out[i, c] = (sig - np.mean(sig)).astype(np.float32)
    return out



def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))
