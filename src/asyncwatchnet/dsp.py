"""Biophysical lead derivation, Beat-Consistency SQI, ambulatory noise mixing, and smartwatch Bode estimation."""

from __future__ import annotations

import glob
import math
import os
import re
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, lfilter, resample_poly, welch

from .progress import ProgressBar

FS = 250
SEG_LEN = 832
FULL_LEN = 2500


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
    """Compute strip-level Beat-Consistency SQI across 3 leads (auto-detects 3.33 s vs 10 s window length)."""
    agg_fn = np.mean if agg == "mean" else np.min
    lead_fn = beat_consistency_sqi_3seg if x_arr.shape[-1] <= 1000 else beat_consistency_sqi_10s
    n_tot = len(x_arr)
    out = np.empty(n_tot, dtype=np.float32)
    pbar = ProgressBar(total=n_tot, desc=desc or "Beat-Consistency SQI", unit="strips") if (desc is not None or n_tot >= 4000) else None
    try:
        for i in range(n_tot):
            out[i] = float(agg_fn([lead_fn(x_arr[i, c]) for c in range(3)]))
            if pbar is not None and ((i + 1) % 256 == 0 or (i + 1) == n_tot):
                pbar.update((i + 1) - pbar.count)
    finally:
        if pbar is not None:
            pbar.close()
    return out


def apply_highpass_filter(x_arr: np.ndarray, cutoff_hz: float = 0.5, fs: int = FS, causal: bool = True) -> np.ndarray:
    """Apply 2nd-order Butterworth high-pass filter (causal real-time lfilter vs zero-phase filtfilt)."""
    b_hp, a_hp = butter(2, cutoff_hz / (0.5 * fs), btype="high")
    out = np.empty_like(x_arr)
    for i in range(len(x_arr)):
        for c in range(x_arr.shape[1]):
            out[i, c] = lfilter(b_hp, a_hp, x_arr[i, c]) if causal else filtfilt(b_hp, a_hp, x_arr[i, c])
    return out


def read_wfdb16_lead0_250hz(hea_path: str, target_fs: int = FS) -> Tuple[Optional[np.ndarray], float]:
    """Read channel 0 (Lead I) of a WFDB format-16 record in physical mV and resample cleanly to 250 Hz."""
    try:
        with open(hea_path) as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        h0 = lines[0].split()
        n_leads, fs_in, n_samp = int(h0[1]), float(h0[2]), int(h0[3])
        ch0 = lines[1].split()
        gb = ch0[2].split("/")[0]
        m = re.match(r"([0-9.eE+-]+)(?:\(([0-9.eE+-]+)\))?", gb)
        gain = float(m.group(1)) if (m and m.group(1)) else 1000.0
        base = float(m.group(2)) if (m and m.group(2)) else 0.0
        dat_path = os.path.join(os.path.dirname(hea_path), ch0[0])
        raw = np.fromfile(dat_path, dtype="<i2")
        if len(raw) < n_samp * n_leads:
            return None, 0.0
        raw = raw[: n_samp * n_leads].reshape(n_samp, n_leads)
        sig = np.nan_to_num((raw[:, 0].astype(np.float64) - base) / gain, nan=0.0)
        if abs(fs_in - target_fs) > 1.0:
            g = math.gcd(int(round(target_fs)), int(round(fs_in)))
            sig = resample_poly(sig, int(round(target_fs)) // g, int(round(fs_in)) // g)
        return sig - np.mean(sig), fs_in
    except Exception:
        return None, 0.0


def estimate_smartwatch_transfer_functions(sw_root: str) -> Dict[str, dict]:
    """Estimate empirical magnitude transfer functions |H_watch(f)| vs Philips TC30 across PhysioNet g59m-vn30."""
    tc_dir = os.path.join(sw_root, "philips_tc30")
    tc_heas = sorted(glob.glob(os.path.join(tc_dir, "**", "*.hea"), recursive=True))
    tc_rels = [os.path.relpath(h, tc_dir) for h in tc_heas]

    def _median_psd(dev_folder: str, nperseg: int):
        heas = sorted(glob.glob(os.path.join(sw_root, dev_folder, "**", "*.hea"), recursive=True))
        psds, f_grid = [], None
        for h in heas[:120]:
            sig, _ = read_wfdb16_lead0_250hz(h, FS)
            if sig is None or len(sig) < nperseg:
                continue
            f, pxx = welch(sig, fs=FS, nperseg=nperseg, noverlap=nperseg // 2)
            psds.append(pxx / (np.median(pxx[(f >= 2.0) & (f <= 15.0)]) + 1e-12))
            f_grid = f
        return f_grid, np.median(np.stack(psds, axis=0), axis=0)

    f_512, ref_512 = _median_psd("philips_tc30", 512)
    f_2048, ref_2048 = _median_psd("philips_tc30", 2048)

    watches = ["applewatch_serie9", "samsunggalaxy6", "fitbitsense2", "withingsscanwatch"]
    out: Dict[str, dict] = {}
    with ProgressBar(total=len(watches), desc="Estimate paired smartwatch Bode TFs", unit="watches") as pbar:
        for dslug in watches:
            _, w_512 = _median_psd(dslug, 512)
            _, w_2048 = _median_psd(dslug, 2048)

            h_512 = np.sqrt((w_512 + 1e-9) / (ref_512 + 1e-9))
            h_512 = np.clip(h_512 / (np.median(h_512[(f_512 >= 2.0) & (f_512 <= 15.0)]) + 1e-9), 0.0, 1.5)

            h_2048_unmasked = np.sqrt((w_2048 + 1e-9) / (ref_2048 + 1e-9))
            h_2048_unmasked = np.clip(h_2048_unmasked / (np.median(h_2048_unmasked[(f_2048 >= 2.0) & (f_2048 <= 15.0)]) + 1e-9), 0.0, 1.5)

            # Paired per-setting harmonic-masked Bode response (eliminates inter-harmonic ADC noise-floor division)
            f_pts, h_pts, nf_fracs = [], [], []
            for rel in tc_rels:
                p_tc = os.path.join(tc_dir, rel)
                p_w = os.path.join(sw_root, dslug, rel)
                if not os.path.exists(p_w):
                    continue
                s_tc, _ = read_wfdb16_lead0_250hz(p_tc, FS)
                s_w, _ = read_wfdb16_lead0_250hz(p_w, FS)
                if s_tc is None or s_w is None or len(s_tc) < 2048 or len(s_w) < 2048:
                    continue
                f, p_ref = welch(s_tc, fs=FS, nperseg=2048, noverlap=1024)
                _, p_dev = welch(s_w, fs=FS, nperseg=2048, noverlap=1024)
                low_m = (f >= 0.12) & (f <= 2.0)
                nf_fracs.append(float(np.mean(p_ref[low_m] < 0.02 * p_ref.max())))
                mask = (p_ref >= 0.02 * p_ref.max()) & (f >= 0.45) & (f <= 60.0)
                pb_mask = (p_ref >= 0.02 * p_ref.max()) & (f >= 2.0) & (f <= 15.0)
                if not mask.any() or not pb_mask.any():
                    continue
                pb = float(np.median(np.sqrt(p_dev[pb_mask] / p_ref[pb_mask])))
                f_pts.append(f[mask])
                h_pts.append(np.clip(np.sqrt(p_dev[mask] / p_ref[mask]) / (pb + 1e-9), 0.0, 1.5))

            f_all, h_all = np.concatenate(f_pts), np.concatenate(h_pts)
            edges = [0.45, 0.70, 1.05, 1.50, 2.20, 4.0, 8.0, 15.0, 25.0, 40.0, 60.0]
            fk, hk = [0.0], [0.0]
            for b0, b1 in zip(edges[:-1], edges[1:]):
                bm = (f_all >= b0) & (f_all < b1)
                if bm.any():
                    fk.append(float(np.median(f_all[bm])))
                    hk.append(float(np.median(h_all[bm])))
            fk.append(125.0)
            hk.append(hk[-1])
            h_bode = np.interp(f_2048, fk, hk)

            out[dslug] = {
                "f_512": f_512,
                "h_512": h_512,
                "f_2048": f_2048,
                "h_2048_unmasked": h_2048_unmasked,
                "h_2048_paired_bode": h_bode,
                "bode_gain_045_085hz": round(float(np.median(h_all[(f_all >= 0.45) & (f_all < 0.85)])), 3),
                "interharmonic_noisefloor_bin_pct": round(100.0 * float(np.mean(nf_fracs)), 1),
            }
            pbar.update(1, postfix=dslug)
    return out


def apply_transfer_function(x_arr: np.ndarray, f_grid: np.ndarray, h_vec: np.ndarray) -> np.ndarray:
    """Filter 3-lead windows in the frequency domain using an empirical magnitude transfer function |H(f)|."""
    t_len = x_arr.shape[-1]
    x_freqs = np.fft.rfftfreq(t_len, d=1.0 / FS)
    h_int = np.interp(x_freqs, f_grid, h_vec)
    h_int[0] = 0.0
    return np.fft.irfft(np.fft.rfft(x_arr, axis=-1) * h_int[None, None, :], n=t_len, axis=-1).astype(np.float32)
