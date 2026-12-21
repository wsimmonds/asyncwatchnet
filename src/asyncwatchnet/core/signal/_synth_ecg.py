"""Deterministic synthetic ECG waveform builders shared across lifecycle tests."""

from __future__ import annotations

import numpy as np
import torch

from asyncwatchnet.core.signal.beats import BEAT_ANCHOR, BEAT_LEN
from asyncwatchnet.core.signal.dsp import FS, SEG_LEN_4LEAD


def _gaussian(t_ms: np.ndarray, center_ms: float, sigma_ms: float, amp_mv: float) -> np.ndarray:
    return amp_mv * np.exp(-0.5 * ((t_ms - center_ms) / max(sigma_ms, 1e-3)) ** 2)


def _synth_single_beat(
    t_rel_ms: np.ndarray,
    qrs_peak_ms: float = 20.0,
    qrs_sigma_ms: float = 10.0,
    r_amp_mv: float = 1.2,
    s_amp_mv: float = 0.25,
    st_elev_mv: float = 0.0,
    t_peak_ms: float = 310.0,
    t_sigma_ms: float = 40.0,
    t_amp_mv: float = 0.35,
    pr_dep_mv: float = 0.0,
    m_notch_ms: float | None = None,
) -> np.ndarray:
    """Synthesize a clean physiological cardiac cycle anchored at QRS onset = 0 ms."""
    sig = np.zeros_like(t_rel_ms, dtype=np.float64)
    # P-wave around -120 ms
    sig += _gaussian(t_rel_ms, -120.0, 18.0, 0.12)
    # Optional PR-segment depression (acute pericarditis Spodick sign) over [-55, -8 ms]
    if abs(pr_dep_mv) > 1e-6:
        pr_env = 0.5 * (1.0 + np.tanh((t_rel_ms + 58.0) / 4.0)) * 0.5 * (1.0 - np.tanh((t_rel_ms + 6.0) / 4.0))
        sig += pr_dep_mv * pr_env
    # Strictly causal QRS depolarization starting at t_rel_ms >= 0 ms
    qrs_gate = (t_rel_ms >= 0.0).astype(np.float64)
    sig += qrs_gate * _gaussian(t_rel_ms, qrs_peak_ms, qrs_sigma_ms, r_amp_mv)
    if m_notch_ms is not None:
        # Second delayed R' peak (wide M-shaped LBBB morphology)
        sig += qrs_gate * _gaussian(t_rel_ms, m_notch_ms, qrs_sigma_ms * 1.1, r_amp_mv * 0.85)
    sig -= qrs_gate * _gaussian(t_rel_ms, qrs_peak_ms + 2.2 * qrs_sigma_ms, qrs_sigma_ms * 0.8, s_amp_mv)
    # ST plateau smoothly bridging J-point to T-wave
    if abs(st_elev_mv) > 1e-6:
        j_ms = (m_notch_ms if m_notch_ms is not None else qrs_peak_ms) + 2.8 * qrs_sigma_ms
        st_env = 0.5 * (1.0 + np.tanh((t_rel_ms - j_ms) / 10.0)) * 0.5 * (1.0 - np.tanh((t_rel_ms - (t_peak_ms - 10.0)) / 18.0))
        sig += st_elev_mv * st_env
    # T-wave centered at t_peak_ms (terminal tail ends ~t_peak_ms + 2.2 * t_sigma_ms)
    sig += _gaussian(t_rel_ms, t_peak_ms, t_sigma_ms, t_amp_mv)
    return sig


def _synth_periodic_lead(
    n_samples: int,
    hr_bpm: float,
    phase_ms: float = 280.0,
    **beat_kwargs,
) -> np.ndarray:
    """Synthesize a periodic single-lead ECG at 250 Hz with QRS onsets spaced by 60_000 / hr_bpm ms."""
    t_ms = np.arange(n_samples, dtype=np.float64) * (1000.0 / float(FS))
    rr_ms = 60000.0 / float(hr_bpm)
    out = np.zeros(n_samples, dtype=np.float64)
    onset = phase_ms
    while onset < t_ms[-1] + 250.0:
        out += _synth_single_beat(t_ms - onset, **beat_kwargs)
        onset += rr_ms
    return out.astype(np.float32)


def _pack_bipolar_4lead(lead_i: np.ndarray, lead_iii: np.ndarray, v2: np.ndarray, v4: np.ndarray) -> torch.Tensor:
    """Pack exact two-electrode bipolar watch leads `[I, III, CR2, CR4]` into `(1, 4, T)` tensor."""
    wct = (2.0 * lead_i + lead_iii) / 3.0
    x4 = np.stack([lead_i, lead_iii, v2 + wct, v4 + wct], axis=0)[None, :, :]
    return torch.from_numpy(x4.astype(np.float32))


def _synth_periodic_ecg(t_len: int, hr_bpm: float = 68.0, st_mv: float = 0.0, amp: float = 1.0) -> np.ndarray:
    t = np.arange(t_len, dtype=np.float64) / float(FS)
    rr = 60.0 / hr_bpm
    y = np.zeros(t_len, dtype=np.float64)
    c = 0.35
    while c < t[-1] - 0.10:
        dt = t - c
        y += amp * np.exp(-0.5 * (dt / 0.014) ** 2)
        y -= 0.25 * amp * np.exp(-0.5 * ((dt - 0.025) / 0.012) ** 2)
        y += st_mv * np.exp(-0.5 * ((dt - 0.10) / 0.045) ** 2)
        y += 0.30 * amp * np.exp(-0.5 * ((dt - 0.24) / 0.055) ** 2)
        c += rr
    return y.astype(np.float32)


def _synth_clean_ecg_beats3(n: int = 80, seed: int = 7) -> np.ndarray:
    """Create realistic synthetic normal [I, III, CR2] 800 ms median beats (anchor Q_on = 50)."""
    rng = np.random.default_rng(seed)
    t = np.arange(BEAT_LEN, dtype=np.float32) - float(BEAT_ANCHOR)
    out = np.zeros((n, 3, BEAT_LEN), dtype=np.float32)
    for i in range(n):
        # Upright P (-22), narrow positive QRS (+10), upright T (+65)
        p_amp = rng.uniform(0.06, 0.14)
        r_amp = rng.uniform(0.65, 1.25)
        s_amp = rng.uniform(0.05, 0.20)
        t_amp = rng.uniform(0.18, 0.40)
        # Lead I: upright P, R, T
        out[i, 0] = (
            p_amp * np.exp(-0.5 * ((t + 22.0) / 5.0) ** 2)
            + r_amp * np.exp(-0.5 * ((t - 9.0) / 3.2) ** 2)
            - s_amp * np.exp(-0.5 * ((t - 18.0) / 3.0) ** 2)
            + t_amp * np.exp(-0.5 * ((t - 66.0) / 14.0) ** 2)
        )
        # Lead III: variable axis (positive or mildly biphasic)
        ax3 = rng.uniform(0.3, 1.1)
        out[i, 1] = (
            0.7 * p_amp * np.exp(-0.5 * ((t + 22.0) / 5.0) ** 2)
            + ax3 * r_amp * np.exp(-0.5 * ((t - 10.0) / 3.5) ** 2)
            - 0.3 * r_amp * np.exp(-0.5 * ((t - 19.0) / 3.5) ** 2)
            + 0.7 * ax3 * t_amp * np.exp(-0.5 * ((t - 68.0) / 14.0) ** 2)
        )
        # CR2: biphasic R + deeper S + positive T
        out[i, 2] = (
            0.5 * p_amp * np.exp(-0.5 * ((t + 21.0) / 5.0) ** 2)
            + 0.65 * r_amp * np.exp(-0.5 * ((t - 8.0) / 3.2) ** 2)
            - 1.15 * r_amp * np.exp(-0.5 * ((t - 18.0) / 4.2) ** 2)
            + 1.1 * t_amp * np.exp(-0.5 * ((t - 64.0) / 14.0) ** 2)
        )
    return out


def _synth_periodic_4lead_strip(n: int = 4, t_len: int = SEG_LEN_4LEAD, invert_lead_i: bool = False) -> np.ndarray:
    """Build clean periodic 250 Hz 4-lead ECG strips `(N, 4, T)` with high Beat-SQI."""
    t_all = np.arange(t_len, dtype=np.float32) / float(FS)
    out = np.zeros((n, 4, t_len), dtype=np.float32)
    rr = 0.80  # 75 bpm -> 3 beats in 2.5 s
    for i in range(n):
        phase_off = 0.15 + 0.03 * i
        for b_start in np.arange(phase_off, t_len / float(FS) - 0.30, rr):
            dt = (t_all - b_start) * float(FS)  # samples from Q_on
            p_w = 0.10 * np.exp(-0.5 * ((dt + 20.0) / 4.5) ** 2)
            r_w = 0.95 * np.exp(-0.5 * ((dt - 8.0) / 2.8) ** 2)
            s_w = -0.18 * np.exp(-0.5 * ((dt - 16.0) / 2.8) ** 2)
            t_w = 0.28 * np.exp(-0.5 * ((dt - 62.0) / 13.0) ** 2)
            l1 = p_w + r_w + s_w + t_w
            out[i, 0] += -l1 if invert_lead_i else l1
            out[i, 1] += 0.6 * p_w + 0.8 * r_w - 0.25 * np.exp(-0.5 * ((dt - 17.0) / 3.0) ** 2) + 0.7 * t_w
            out[i, 2] += 0.4 * p_w + 0.55 * r_w - 1.10 * np.exp(-0.5 * ((dt - 17.0) / 3.8) ** 2) + 1.1 * t_w
            out[i, 3] += 0.6 * p_w + 1.15 * r_w - 0.35 * np.exp(-0.5 * ((dt - 17.0) / 3.2) ** 2) + 0.9 * t_w
    return out

