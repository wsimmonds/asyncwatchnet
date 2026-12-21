"""Variable-length Best-K-beat windowing and bradycardia benchmark suite."""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from ...adapters.cli.base import Command, CommandStage, CommandTier, add_checkpoint_arg, add_runtime_args
from ...adapters.cohorts.georgia import ensure_georgia_10k_8lead_250hz
from ...adapters.cohorts.mimic.ingest import load_mimic_fold, load_mimic_fold_lat3
from ...adapters.cohorts.mimic.parser import build_mimic_6head_labels_deterministic
from ...adapters.cohorts.nstdb import ensure_nstdb_250hz
from ...adapters.cohorts.ptbxl import (
    build_ptbxl_6head_labels,
    ensure_ptbxl_f9_f10_250hz,
    ensure_ptbxl_f9_f10_lat3_250hz,
    ensure_ptbxl_metadata,
)
from ...core.models.clinical import (
    infer_ensemble_logits_and_sqi,
    load_clinical_checkpoint,
)
from ...core.signal.beats import (
    BEAT_ANCHOR,
    BEAT_LEN,
    compute_adaptive_isoelectric_baseline_gpu,
    detect_qrs_onset_anchors_gpu,
)
from ...core.signal.dsp import (
    FS,
    derive_bipolar_8lead_chest,
)
from ...core.triage.conformal import calc_auroc
from ...core.triage.safety import (
    apply_clinical_triage,
    apply_logit_combiner,
    compute_stage2_differential_probs,
)
from ..calibration.capture import (
    _inject_intermittent_motion_burst,
    select_best_sqi_windows_gpu,
)
from ..evaluation.vault import _build_mimic_f9_stress_indices, _snomed_mask


def _select_sqi_fallback_mask(
    primary_tri: Dict[str, np.ndarray],
    backup_tri: Dict[str, np.ndarray],
) -> np.ndarray:
    """Adopt backup capture only when primary fails the SQI gate and backup passes it."""
    return (~np.asarray(primary_tri["gate_pass"], dtype=bool)) & np.asarray(backup_tri["gate_pass"], dtype=bool)



def _merge_triage_dicts(
    use_backup: np.ndarray,
    primary_tri: Dict[str, np.ndarray],
    backup_tri: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Select per-sample entries from backup or primary triage dicts, preserving all keys."""
    return {
        k: np.where(use_backup, backup_tri[k], primary_val)
        for k, primary_val in primary_tri.items()
    }



@torch.no_grad()
def select_best_k_beat_windows_gpu(
    x4_10s: np.ndarray,
    k_beats: int,
    device: torch.device,
    min_len: int = 320,
    max_len: int = 1536,
    bucket_step: int = 32,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select each lead's highest Beat-SQI contiguous `k_beats`-beat window from `(N, 4, 2500)` 10 s strips on GPU.

    Returns `(starts_4=(N,4), win_lens=(N,), found_all4=(N,))` with zero artificial padding and exact native 250 Hz timing.
    """
    import torch.nn.functional as F

    from ...core.signal.filters import (
        TRUNK_LPF_CUTOFF_HZ,
        TRUNK_LPF_TAPS,
        apply_linear_phase_fir_gpu,
        build_linear_phase_lpf_kernel,
    )

    assert k_beats >= 2, f"k_beats must be >= 2, got {k_beats}"
    n, n_ch, t_full = x4_10s.shape
    post_len = BEAT_LEN - BEAT_ANCHOR  # 150 samples (600 ms)
    sqi_st, sqi_ed = BEAT_ANCHOR - 8, BEAT_ANCHOR + 112
    k_max = 36  # Supports up to ~216 bpm across a 10 s strip
    lpf_kern = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS).to(device)

    best_st_all = np.zeros((n, n_ch), dtype=np.int64)
    best_ed_all = np.full((n, n_ch), 624, dtype=np.int64)
    found_all = np.zeros((n, n_ch), dtype=bool)

    for i in range(0, n, batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x4_10s[i : i + batch_size], dtype=np.float32)).to(device)
        bsz = xb.shape[0]
        xb = xb - xb.mean(dim=-1, keepdim=True)
        xb = apply_linear_phase_fir_gpu(xb, lpf_kern)
        xb = xb - xb.mean(dim=-1, keepdim=True)

        flat = xb.reshape(bsz * n_ch, 1, t_full)
        pad_tr = 125
        trend = F.avg_pool1d(F.pad(flat, (pad_tr, pad_tr), mode="replicate"), kernel_size=2 * pad_tr + 1, stride=1)
        c = (flat - trend).squeeze(1)

        cdiff = F.pad(c[:, 4:] - c[:, :-4], (2, 2), mode="replicate")
        en = F.avg_pool1d(F.pad((cdiff * cdiff).unsqueeze(1), (5, 5), mode="replicate"), kernel_size=11, stride=1).squeeze(1)
        en_sorted = torch.sort(en, dim=-1).values
        q96 = en_sorted[:, round(0.96 * (t_full - 1))].unsqueeze(-1)
        thr = torch.clamp(0.24 * q96, min=1e-5)

        t_idx = torch.arange(t_full, device=device, dtype=torch.float32).unsqueeze(0)
        en_tie = en + t_idx * 1e-11
        local_max = F.max_pool1d(F.pad(en_tie.unsqueeze(1), (55, 55), mode="replicate"), kernel_size=111, stride=1).squeeze(1)
        init_margin = (t_idx >= float(BEAT_ANCHOR + 4)) & (t_idx < float(t_full - post_len + 28))
        is_peak = (en_tie >= local_max) & (en > thr) & init_margin

        peak_scores = torch.where(is_peak, en, torch.full_like(en, -1.0))
        top_vals, top_pos = torch.topk(peak_scores, k=k_max, dim=-1)
        valid_peaks = top_vals > 0.0

        q_on_pos = detect_qrs_onset_anchors_gpu(c, top_pos, valid_peaks, lookback_samples=36)
        valid_peaks = valid_peaks & (q_on_pos >= BEAT_ANCHOR) & ((q_on_pos + post_len) <= t_full)

        sort_key = torch.where(valid_peaks, q_on_pos, torch.full_like(q_on_pos, t_full + 10000))
        q_sorted, order = torch.sort(sort_key, dim=-1)
        v_sorted = torch.gather(valid_peaks, 1, order)
        q_safe = q_sorted.clamp(0, t_full - 1)

        n_valid = v_sorted.sum(dim=-1)
        rr_diffs = (q_sorted[:, 1:] - q_sorted[:, :-1]).float() / float(FS)
        idx_k = torch.arange(k_max - 1, device=device).unsqueeze(0)
        rr_valid = (idx_k < (n_valid - 1).unsqueeze(-1)) & (rr_diffs >= 0.24) & (rr_diffs <= 2.40)
        n_rr = rr_valid.sum(dim=-1)
        n_rr_c = n_rr.clamp(min=1)
        rr_inf = torch.where(rr_valid, rr_diffs, torch.full_like(rr_diffs, 1e6))
        rr_s = torch.sort(rr_inf, dim=-1).values
        rr_med = 0.5 * (
            torch.gather(rr_s, 1, ((n_rr_c - 1) // 2).unsqueeze(-1))
            + torch.gather(rr_s, 1, (n_rr_c // 2).unsqueeze(-1))
        ).squeeze(-1)
        rr_med = torch.where(n_rr >= 1, rr_med.clamp(0.30, 2.00), torch.full_like(rr_med, 0.85))

        rel_beat = torch.arange(-BEAT_ANCHOR, post_len, device=device, dtype=torch.int64).view(1, 1, BEAT_LEN)
        gather_idx = (q_safe.unsqueeze(-1) + rel_beat).clamp(0, t_full - 1)
        beats_raw = torch.gather(c.unsqueeze(1).expand(-1, k_max, -1), dim=2, index=gather_idx)
        iso_ref, _, _ = compute_adaptive_isoelectric_baseline_gpu(beats_raw, rr_med, anchor=BEAT_ANCHOR)
        beats = beats_raw - iso_ref

        q_grp = q_safe.unfold(1, k_beats, 1)  # (M, S, K)
        v_grp = v_sorted.unfold(1, k_beats, 1).all(dim=-1)  # (M, S)
        rr_grp = q_grp[:, :, 1:] - q_grp[:, :, :-1]
        rr_ok = ((rr_grp >= 60) & (rr_grp <= 625)).all(dim=-1)

        st_grp = (q_grp[:, :, 0] - (BEAT_ANCHOR + 8)).clamp(min=0)
        ed_grp = (q_grp[:, :, -1] + (post_len + 8)).clamp(max=t_full)
        span_ok = (ed_grp - st_grp) <= max_len

        b_sub = beats[:, :, sqi_st:sqi_ed].unfold(1, k_beats, 1)  # (M, S, 120, K)
        b_sort = torch.sort(b_sub, dim=-1).values
        if k_beats % 2 == 1:
            med = b_sort[:, :, :, k_beats // 2 : k_beats // 2 + 1]
        else:
            med = 0.5 * (
                b_sort[:, :, :, k_beats // 2 - 1 : k_beats // 2]
                + b_sort[:, :, :, k_beats // 2 : k_beats // 2 + 1]
            )
        m_z = med - med.mean(dim=2, keepdim=True)
        b_z = b_sub - b_sub.mean(dim=2, keepdim=True)
        m_n = torch.sqrt((m_z * m_z).sum(dim=2, keepdim=True) + 1e-6)
        b_n = torch.sqrt((b_z * b_z).sum(dim=2, keepdim=True) + 1e-6)
        corr = ((b_z * m_z).sum(dim=2) / (m_n.squeeze(2) * b_n.squeeze(2) + 1e-6)).clamp(-1.0, 1.0)
        grp_sqi = corr.mean(dim=-1)
        grp_sqi = torch.where(v_grp & rr_ok & span_ok, grp_sqi, torch.full_like(grp_sqi, -2.0))

        best_val, best_j = grp_sqi.max(dim=-1)
        ar = torch.arange(bsz * n_ch, device=device)
        b_st = st_grp[ar, best_j].reshape(bsz, n_ch).cpu().numpy()
        b_ed = ed_grp[ar, best_j].reshape(bsz, n_ch).cpu().numpy()
        b_ok = (best_val > -1.5).reshape(bsz, n_ch).cpu().numpy()

        best_st_all[i : i + bsz] = b_st
        best_ed_all[i : i + bsz] = b_ed
        found_all[i : i + bsz] = b_ok

    # Quantize per-record window length to exact `bucket_step` multiples (zero padding, native 250 Hz ECG!)
    spans = np.where(found_all, best_ed_all - best_st_all, 624)
    mids = np.where(found_all, (best_st_all + best_ed_all) // 2, t_full // 2)
    raw_lens = np.clip(spans.max(axis=1), min_len, max_len)
    win_lens = ((raw_lens + bucket_step - 1) // bucket_step) * bucket_step
    win_lens = np.clip(win_lens, min_len, max_len).astype(np.int64)

    starts_4 = np.clip(mids - (win_lens[:, None] // 2), 0, t_full - win_lens[:, None]).astype(np.int64)
    return starts_4, win_lens, found_all.all(axis=1)



@torch.no_grad()
def infer_bucketed_variable_len(
    models: Any,
    x4_10s: np.ndarray,
    starts_4: np.ndarray,
    win_lens: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run exact zero-padding `AsyncWatchNet-v4` ensemble inference across variable-length beat-count windows."""
    n = len(x4_10s)
    n_h = int(getattr(models[0], "n_heads", 6)) if models else 6
    logits_out = np.empty((n, n_h), dtype=np.float32)
    sqi_out = np.empty((n, 4), dtype=np.float32)
    for wl in np.unique(win_lens):
        wl_i = int(wl)
        idx = np.flatnonzero(win_lens == wl_i)
        xb = np.empty((len(idx), 4, wl_i), dtype=np.float32)
        for j, rec_i in enumerate(idx):
            for c in range(4):
                st = int(starts_4[rec_i, c])
                xb[j, c] = x4_10s[rec_i, c, st : st + wl_i]
        lg_b, sq_b = infer_ensemble_logits_and_sqi(models, xb, device=device, batch_size=batch_size)
        logits_out[idx] = lg_b
        sqi_out[idx] = sq_b
    return logits_out, sqi_out



def _slice_fixed_4lead_window(x4_10s: np.ndarray, win_len: int) -> np.ndarray:
    """Slice 4 leads sequentially across 10 s (strictly disjoint for 2.5 s; evenly staggered for 3.33 s / 5.0 s)."""
    n, _, t_full = x4_10s.shape
    max_s = max(t_full - win_len, 0)
    starts = [round(k * max_s / 3.0) for k in range(4)]
    out = np.empty((n, 4, win_len), dtype=np.float32)
    for c, st in enumerate(starts):
        out[:, c, :] = x4_10s[:, c, st : st + win_len]
    return out



def _estimate_hr_bpm_from_10s(x4_10s: np.ndarray) -> np.ndarray:
    """Fast deterministic resting HR (bpm) from 10 s bipolar strips (Lead I + CR2 median RR) for bradycardia audit."""
    n = len(x4_10s)
    hrs = np.full(n, 70.0, dtype=np.float32)
    win_ma = np.ones(75, dtype=np.float32) / 75.0
    for i in range(n):
        rr_all = []
        for ch in (0, 2):  # Lead I and CR2
            s = x4_10s[i, ch, ::2].astype(np.float32)  # 125 Hz (1250 samples = 10 s)
            c = s - np.convolve(s, win_ma, mode="same")
            en = np.convolve((c[2:] - c[:-2]) ** 2, np.ones(5, dtype=np.float32) / 5.0, mode="same")
            thr = max(0.30 * float(np.percentile(en, 97)), 1e-5)
            peaks, t = [], 20
            t_lim = len(c) - 25
            while t < t_lim:
                if en[t] > thr:
                    best = t + int(np.argmax(en[t : min(t + 25, t_lim)]))
                    peaks.append(best)
                    t = best + 38
                else:
                    t += 1
            if len(peaks) >= 3:
                diffs = np.diff(peaks).astype(np.float64) / 125.0
                valid = diffs[(diffs >= 0.30) & (diffs <= 2.10)]
                if len(valid) >= 2:
                    rr_all.append(float(np.median(valid)))
        if rr_all:
            hrs[i] = float(np.clip(60.0 / float(np.median(rr_all)), 28.0, 200.0))
    return hrs



def run_window_and_brady_benchmark(
    cache_dir: str,
    checkpoint_path: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    mimic_cap: int = 10000,
) -> Dict[str, Any]:
    """Zero-retraining Fixed-Time (`2.5s/3.33s/5.0s`) vs. Fixed-Beat (`K=2,3,4`) benchmark across the full clinical spectrum.

    Evaluates across PTB-XL Fold 10 (Clean + `0 dB` 3.0 s motion burst), US Georgia 10k (0-shot + BER), and
    MIMIC-IV-ECG Fold 9 (BER, Pericarditis, Old Scar) across the full heart-rate spectrum
    (`Brady < 55 bpm`, `Normal 55-100 bpm`, `Tachy > 100 bpm`).
    """

    t0 = time.time()
    os.makedirs(out_artifacts_dir, exist_ok=True)
    mimic_dir = packed_mimic_dir or os.path.join(cache_dir, "mimic_iv_ecg_250hz_5lead")
    models, c4_always, _, _, _, raw_ck, v4_sha = load_clinical_checkpoint(checkpoint_path, device)
    comb4 = raw_ck.get("logit_combiner_4lead") or c4_always.get("logit_combiner")
    s2_4 = raw_ck.get("stage2_diff_4lead") or c4_always.get("stage2_diff")
    has_s2_4 = bool(s2_4 and s2_4.get("enabled"))
    nstdb = ensure_nstdb_250hz(cache_dir)

    def _summarize(
        p4: np.ndarray,
        pd4: Optional[np.ndarray],
        tri: Dict[str, np.ndarray],
        win_lens_s: np.ndarray,
        m_ac: np.ndarray,
        m_ctrl: np.ndarray,
        m_norm: np.ndarray,
        m_brady: np.ndarray,
        m_tachy: np.ndarray,
        m_ste: Optional[np.ndarray] = None,
        m_ber: Optional[np.ndarray] = None,
        m_peric: Optional[np.ndarray] = None,
        m_old: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        keep = m_ac | (m_ctrl & (~m_ac))
        ctrl = m_ctrl & (~m_ac)
        m_mid = (~m_brady) & (~m_tachy)
        br_norm = m_norm & m_brady

        def _pct(mask: np.ndarray, vals: np.ndarray) -> float:
            return round(100.0 * float(vals[mask].mean()), 2) if int(mask.sum()) > 0 else float("nan")

        ber_auroc = float("nan")
        ber_fa = float("nan")
        if m_ste is not None and m_ber is not None and int(m_ste.sum()) >= 5 and int(m_ber.sum()) >= 5:
            mb = m_ste | m_ber
            score_b = pd4[mb] if pd4 is not None else p4[mb, 0]
            ber_auroc = round(float(calc_auroc(m_ste[mb].astype(np.int64), score_b)), 4)
            ber_fa = _pct(m_ber, tri["pred_alert"])

        peric_safe = _pct(m_peric, tri["pred_safe"]) if m_peric is not None else float("nan")
        old_fa = _pct(m_old, tri["pred_alert"]) if m_old is not None else float("nan")

        return {
            "n_total": len(win_lens_s),
            "n_brady_lt55": int(m_brady.sum()),
            "n_tachy_gt100": int(m_tachy.sum()),
            "n_brady_norm": int(br_norm.sum()),
            "mean_win_s": round(float(win_lens_s.mean()), 2),
            "brady_win_s": round(float(win_lens_s[m_brady].mean()), 2) if int(m_brady.sum()) > 0 else float("nan"),
            "tachy_win_s": round(float(win_lens_s[m_tachy].mean()), 2) if int(m_tachy.sum()) > 0 else float("nan"),
            "auroc_4l_h0": round(float(calc_auroc(m_ac[keep].astype(np.int64), p4[keep, 0])), 4),
            "cov_pct": round(100.0 * (1.0 - float(tri["pred_safe"][m_ac].mean())), 2),
            "ro_spec_pct": _pct(ctrl, tri["pred_safe"]),
            "ri_sens_pct": _pct(m_ac, tri["pred_alert"]),
            "ri_spec_pct": round(100.0 * (1.0 - float(tri["pred_alert"][ctrl].mean())), 2),
            "norm_clear_pct": _pct(m_norm, tri["pred_safe"]),
            "all_sqi_fail_pct": round(100.0 * float((~tri["gate_pass"]).mean()), 2),
            "norm_sqi_fail_pct": _pct(m_norm, ~tri["gate_pass"]),
            "brady_sqi_fail_pct": _pct(m_brady, ~tri["gate_pass"]),
            "midhr_sqi_fail_pct": _pct(m_mid, ~tri["gate_pass"]),
            "tachy_sqi_fail_pct": _pct(m_tachy, ~tri["gate_pass"]),
            "brady_norm_clear_pct": _pct(br_norm, tri["pred_safe"]),
            "ber_auroc": ber_auroc,
            "ber_fa_pct": ber_fa,
            "peric_safe_pct": peric_safe,
            "old_scar_fa_pct": old_fa,
            "_raw_tri": tri,
            "_raw_p4": p4,
            "_raw_pd4": pd4,
            "_raw_win_s": win_lens_s,
        }

    def _eval_from_lg_sq(
        lg: np.ndarray,
        sq: np.ndarray,
        win_lens_s: np.ndarray,
        m_ac: np.ndarray,
        m_ctrl: np.ndarray,
        m_norm: np.ndarray,
        m_brady: np.ndarray,
        m_tachy: np.ndarray,
        m_ste: Optional[np.ndarray] = None,
        m_ber: Optional[np.ndarray] = None,
        m_peric: Optional[np.ndarray] = None,
        m_old: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        p4 = apply_logit_combiner(lg, comb4)
        pd4 = compute_stage2_differential_probs(lg, s2_4) if has_s2_4 else None
        tri = apply_clinical_triage(p4, sq, c4_always, has_lead4=np.ones(len(lg), dtype=bool), p_ste_diff=pd4)
        return _summarize(
            p4, pd4, tri, win_lens_s, m_ac, m_ctrl, m_norm, m_brady, m_tachy,
            m_ste=m_ste, m_ber=m_ber, m_peric=m_peric, m_old=m_old,
        )

    def _run_cohort(
        label: str,
        x4_10s: np.ndarray,
        m_ac: np.ndarray,
        m_ctrl: np.ndarray,
        m_norm: np.ndarray,
        m_ste: Optional[np.ndarray] = None,
        m_ber: Optional[np.ndarray] = None,
        m_peric: Optional[np.ndarray] = None,
        m_old: Optional[np.ndarray] = None,
        run_burst: bool = False,
    ) -> Dict[str, Any]:
        hr = _estimate_hr_bpm_from_10s(x4_10s)
        m_brady = hr < 55.0
        m_tachy = hr > 100.0
        n = len(x4_10s)
        print(
            f"[window] {label}: N={n:,} | Brady<55={int(m_brady.sum()):,} | "
            f"Mid={int(((~m_brady) & (~m_tachy)).sum()):,} | Tachy>100={int(m_tachy.sum()):,}",
            flush=True,
        )

        def _eval_fixed(x_in: np.ndarray, wl: int) -> Dict[str, Any]:
            lg, sq = infer_ensemble_logits_and_sqi(models, _slice_fixed_4lead_window(x_in, wl), device=device, batch_size=512)
            return _eval_from_lg_sq(
                lg, sq, np.full(n, wl / float(FS), dtype=np.float32),
                m_ac, m_ctrl, m_norm, m_brady, m_tachy, m_ste=m_ste, m_ber=m_ber, m_peric=m_peric, m_old=m_old,
            )

        def _eval_best_time(x_in: np.ndarray, wl: int) -> Dict[str, Any]:
            seg, _ = select_best_sqi_windows_gpu(x_in, wl, device=device)
            lg, sq = infer_ensemble_logits_and_sqi(models, seg, device=device, batch_size=512)
            return _eval_from_lg_sq(
                lg, sq, np.full(n, wl / float(FS), dtype=np.float32),
                m_ac, m_ctrl, m_norm, m_brady, m_tachy, m_ste=m_ste, m_ber=m_ber, m_peric=m_peric, m_old=m_old,
            )

        def _eval_best_k(x_in: np.ndarray, k_beats: int) -> Dict[str, Any]:
            st4, wl_arr, _ = select_best_k_beat_windows_gpu(x_in, k_beats=k_beats, device=device)
            lg, sq = infer_bucketed_variable_len(models, x_in, st4, wl_arr, device=device, batch_size=512)
            return _eval_from_lg_sq(
                lg, sq, wl_arr.astype(np.float32) / float(FS),
                m_ac, m_ctrl, m_norm, m_brady, m_tachy, m_ste=m_ste, m_ber=m_ber, m_peric=m_peric, m_old=m_old,
            )

        def _sqi_fallback(r_primary: Dict[str, Any], r_backup: Dict[str, Any]) -> Dict[str, Any]:
            use_bk = _select_sqi_fallback_mask(r_primary["_raw_tri"], r_backup["_raw_tri"])
            p_ad = np.where(use_bk[:, None], r_backup["_raw_p4"], r_primary["_raw_p4"])
            pd_ad = (
                np.where(use_bk, r_backup["_raw_pd4"], r_primary["_raw_pd4"])
                if (r_primary["_raw_pd4"] is not None and r_backup["_raw_pd4"] is not None)
                else None
            )
            tri_ad = _merge_triage_dicts(use_bk, r_primary["_raw_tri"], r_backup["_raw_tri"])
            w_ad = np.where(use_bk, r_backup["_raw_win_s"], r_primary["_raw_win_s"])
            res = _summarize(
                p_ad, pd_ad, tri_ad, w_ad, m_ac, m_ctrl, m_norm, m_brady, m_tachy,
                m_ste=m_ste, m_ber=m_ber, m_peric=m_peric, m_old=m_old,
            )
            res["fallback_used_pct"] = round(100.0 * float(use_bk.mean()), 2)
            return res

        def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in d.items() if not k.startswith("_")}

        r_f25 = _eval_fixed(x4_10s, 624)
        r_f33 = _eval_fixed(x4_10s, 832)
        r_f50 = _eval_fixed(x4_10s, 1248)
        r_b25 = _eval_best_time(x4_10s, 624)
        r_b33 = _eval_best_time(x4_10s, 832)
        r_b50 = _eval_best_time(x4_10s, 1248)
        r_k2 = _eval_best_k(x4_10s, 2)
        r_k3 = _eval_best_k(x4_10s, 3)
        r_k4 = _eval_best_k(x4_10s, 4)

        out_c: Dict[str, Any] = {
            "fixed_2.5s": _clean(r_f25),
            "fixed_3.33s": _clean(r_f33),
            "fixed_5.0s": _clean(r_f50),
            "best_sqi_2.5s": _clean(r_b25),
            "best_sqi_3.33s": _clean(r_b33),
            "best_sqi_2.5s_fb_5s": _clean(_sqi_fallback(r_b25, r_b50)),
            "best_k2_beats": _clean(r_k2),
            "best_k3_beats": _clean(r_k3),
            "best_k4_beats": _clean(r_k4),
            "best_k3_fb_k2": _clean(_sqi_fallback(r_k3, r_k2)),
        }

        if run_burst:
            x_burst = _inject_intermittent_motion_burst(x4_10s, nstdb, burst_len=750, snr_db=0.0, seed=40499)
            rb_f25 = _eval_fixed(x_burst, 624)
            rb_t25 = _eval_best_time(x_burst, 624)
            rb_k2 = _eval_best_k(x_burst, 2)
            rb_k3 = _eval_best_k(x_burst, 3)
            out_c["burst0dB_fixed_2.5s"] = _clean(rb_f25)
            out_c["burst0dB_best_sqi_2.5s"] = _clean(rb_t25)
            out_c["burst0dB_best_k2_beats"] = _clean(rb_k2)
            out_c["burst0dB_best_k3_beats"] = _clean(rb_k3)
            out_c["burst0dB_best_k3_fb_k2"] = _clean(_sqi_fallback(rb_k3, rb_k2))
        return out_c

    # 1. PTB-XL Fold 10 (Europe, Sealed Vault — Clean + 0 dB Motion Burst)
    df_ptb = ensure_ptbxl_metadata(cache_dir)
    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df_ptb)
    ptb_lat3 = ensure_ptbxl_f9_f10_lat3_250hz(cache_dir, df_ptb)
    idx_f10 = np.where(ptb_f910["fold"] == 10)[0]
    df_f10 = df_ptb[df_ptb["strat_fold"].isin([9, 10])].iloc[idx_f10].copy().reset_index(drop=True)
    x8_f10 = np.concatenate([ptb_f910["X5"][idx_f10].astype(np.float32), ptb_lat3[idx_f10].astype(np.float32)], axis=1)
    x4_f10_10s = derive_bipolar_8lead_chest(x8_f10)[:, [0, 1, 3, 5], :]
    Y_f10, M_f10 = build_ptbxl_6head_labels(df_f10)
    f10_ctrl = (Y_f10[:, 0] == 0) & (Y_f10[:, 1] == 0) & (Y_f10[:, 2] == 0) & (M_f10[:, 1] == 1)
    f10_ac = df_f10["is_acute"].values == 1
    f10_old = (Y_f10[:, 2] == 1.0) & (Y_f10[:, 0] == 0.0) & (Y_f10[:, 1] == 0.0)
    f10_norm = (
        np.array([float((ast.literal_eval(s) if isinstance(s, str) else dict(s)).get("NORM", 0.0)) >= 50.0 for s in df_f10["scp_codes"].values], dtype=bool)
        & f10_ctrl
        & (Y_f10[:, 3] == 0)
    )

    # 2. US Georgia 10k (Emory, Zero-Shot External + BER)
    ga8_data, _ = ensure_georgia_10k_8lead_250hz(cache_dir)
    x4_ga_10s = derive_bipolar_8lead_chest(ga8_data["X8_full"].astype(np.float32))[:, [0, 1, 3, 5], :]
    dx_g = [set(str(s).replace(" ", "").split(",")) - {""} for s in ga8_data["dx_full"]]
    g_ste = _snomed_mask(dx_g, {"164931005"})
    g_ere = _snomed_mask(dx_g, {"428417006"})
    g_ctrl = ~(_snomed_mask(dx_g, {"164865005", "413444003", "426434006", "425419005", "425623009", "164931005", "164917005", "429622005", "164930006", "164934002", "428750005", "59931005"}))
    g_ac = g_ste & (~g_ere)
    g_ber = g_ere & (~g_ste) & g_ctrl
    g_norm = _snomed_mask(dx_g, {"426783006"}) & g_ctrl & (~_snomed_mask(dx_g, {"164909002", "59118001", "164873001", "251146004", "428417006"}))

    cohorts_out: Dict[str, Any] = {
        "ptbxl_f10": _run_cohort("PTB-XL F10", x4_f10_10s, f10_ac, f10_ctrl, f10_norm, m_old=f10_old, run_burst=True),
        "georgia_10k": _run_cohort("US Georgia 10k", x4_ga_10s, g_ac, g_ctrl, g_norm, m_ste=g_ac, m_ber=g_ber, run_burst=False),
    }

    # 3. MIMIC-IV-ECG Fold 9 (Boston Sealed Vault — BER, Pericarditis n=225, Old Scar, Full HR Spectrum)
    if os.path.exists(os.path.join(mimic_dir, "fold_9.npy")) and os.path.exists(os.path.join(mimic_dir, "fold_9_lat3.npy")):
        x5_f9, meta_f9m = load_mimic_fold(mimic_dir, fold=9, mmap_mode="r")
        xl_f9 = load_mimic_fold_lat3(mimic_dir, fold=9, mmap_mode="r")
        v9_rows = np.flatnonzero(meta_f9m["decode_ok"].astype(bool).values & meta_f9m["is_full_10s"].astype(bool).values)
        meta_9 = meta_f9m.iloc[v9_rows].reset_index(drop=True)
        Y9_6, M9_6, aux9 = build_mimic_6head_labels_deterministic(meta_9)
        keep_u9 = aux9["usable_mask"]
        v9_rows = v9_rows[keep_u9]
        meta_9 = meta_9.iloc[np.flatnonzero(keep_u9)].reset_index(drop=True)
        Y9_6, M9_6 = Y9_6[keep_u9], M9_6[keep_u9]
        aux9 = {k: v[keep_u9] for k, v in aux9.items()}
        sub_idx = _build_mimic_f9_stress_indices(meta_9, Y9_6, max_total=mimic_cap) if mimic_cap > 0 else np.arange(len(v9_rows))
        sel_raw = v9_rows[sub_idx]
        Y9_s = Y9_6[sub_idx]
        aux9_s = {k: v[sub_idx] for k, v in aux9.items()}

        x4_m9_10s = np.empty((len(sel_raw), 4, 2500), dtype=np.float32)
        for st_i in range(0, len(sel_raw), 2048):
            ed_i = min(st_i + 2048, len(sel_raw))
            r_sl = sel_raw[st_i:ed_i]
            x8_b = np.concatenate([np.asarray(x5_f9[r_sl], dtype=np.float32), np.asarray(xl_f9[r_sl], dtype=np.float32)], axis=1)
            x4_m9_10s[st_i:ed_i] = derive_bipolar_8lead_chest(x8_b)[:, [0, 1, 3, 5], :]

        m9_ctrl = aux9_s["is_control"]
        m9_ac = aux9_s["is_definite_acute_mi"]
        m9_ste = Y9_s[:, 0] == 1.0
        m9_old = (Y9_s[:, 2] == 1.0) & (Y9_s[:, 0] == 0.0) & (Y9_s[:, 1] == 0.0)
        m9_ber = (Y9_s[:, 4] == 1.0) & m9_ctrl
        m9_peric = (Y9_s[:, 5] == 1.0) & m9_ctrl
        m9_norm = aux9_s["is_pure_normal"]
        cohorts_out["mimic_f9"] = _run_cohort(
            "MIMIC Fold 9", x4_m9_10s, m9_ac, m9_ctrl, m9_norm,
            m_ste=m9_ste, m_ber=m9_ber, m_peric=m9_peric, m_old=m9_old, run_burst=False,
        )

    report = {
        "suite": "AsyncWatchNet-v4 Fixed-Time vs. Fixed-Beat (K=2/3/4) Full-Spectrum Benchmark",
        "checkpoint_sha256": v4_sha,
        "elapsed_seconds": 0.0,
        "cohorts": cohorts_out,
    }
    report["elapsed_seconds"] = round(time.time() - t0, 2)
    json_name = "asyncwatchnet_v4_window_brady_benchmark.json"
    json_path = os.path.join(out_artifacts_dir, json_name)
    tmp_j = f"{json_path}.tmp.{os.getpid()}"
    with open(tmp_j, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp_j, json_path)
    report["json_artifact"] = json_name
    return report



def print_window_benchmark_summary(rep: Dict[str, Any]) -> None:
    """Print full-spectrum Fixed-Time vs. Fixed-Beat comparison across HR bands, BER, Pericarditis, Scar, & Bursts."""
    print(f"\n=== {rep.get('suite', 'V4 Window/Beat Benchmark')} ({rep.get('elapsed_seconds', 0):.1f}s) ===")
    for cname, rows in rep.get("cohorts", {}).items():
        first = next(iter(rows.values()))
        print(
            f"\n--- {cname} (N={first['n_total']:,} | Brady<55={first['n_brady_lt55']:,}, "
            f"Tachy>100={first.get('n_tachy_gt100', 0):,}) ---"
        )
        print(
            "  Regime                 | Win(All/Br/Ta) | AUROC  | Cov%  | RO_Sp | RI(Sens/Spec)  | NormClr | "
            "SQI_Fail(All/Br/Mid/Ta) | BER(AUC/FA) | PericSafe | OldFA"
        )
        for rname, r in rows.items():
            w_str = f"{r['mean_win_s']:4.2f}/{r['brady_win_s']:4.2f}/{r['tachy_win_s']:4.2f}s"
            sq_str = f"{r['all_sqi_fail_pct']:4.1f}/{r['brady_sqi_fail_pct']:4.1f}/{r['midhr_sqi_fail_pct']:4.1f}/{r['tachy_sqi_fail_pct']:4.1f}%"
            ber_str = f"{r['ber_auroc']:.3f}/{r['ber_fa_pct']:4.1f}%" if not np.isnan(r["ber_auroc"]) else "   n/a     "
            per_str = f"{r['peric_safe_pct']:6.2f}%" if not np.isnan(r["peric_safe_pct"]) else "   n/a "
            old_str = f"{r['old_scar_fa_pct']:4.1f}%" if not np.isnan(r["old_scar_fa_pct"]) else " n/a "
            print(
                f"  {rname:22s} | {w_str:14s} | {r['auroc_4l_h0']:.4f} | {r['cov_pct']:5.1f} | {r['ro_spec_pct']:5.1f} | "
                f"{r['ri_sens_pct']:5.1f}%/{r['ri_spec_pct']:6.2f}% | {r['norm_clear_pct']:6.1f}% | "
                f"{sq_str:23s} | {ber_str:11s} | {per_str:9s} | {old_str}"
            )



class WindowBenchmarkCommand(Command):
    name = "window-benchmark"
    help = "Test how recording duration (2.5 s vs. 3.33 s vs. 5.0 s), adaptive 5 s fallback, motion bursts, and slow heart rates (bradycardia) affect accuracy."
    stage = CommandStage.BENCHMARKS
    tier = CommandTier.ADVANCED
    make_target = "window-benchmark"
    default_gpu = "L4"
    memory_gb = 32
    timeout_s = 1200
    expected_outputs = (
        ("artifacts/asyncwatchnet_v4_window_brady_benchmark.json", "{out_dir}/asyncwatchnet_v4_window_brady_benchmark.json"),
    )

    @classmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        add_runtime_args(parser, default_provider="modal", include_packed_dir=False, gpu_hint="L4")
        add_checkpoint_arg(parser)

    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        from ...adapters.providers import run_window_benchmark_on_modal
        from ..runtime import resolve_device

        if use_modal:
            report = run_window_benchmark_on_modal(
                checkpoint_path=args.checkpoint,
                out_artifacts_dir=args.out_dir,
                gpu=args.gpu,
                env_file=args.env_file,
            )
        else:
            report = run_window_and_brady_benchmark(
                cache_dir=args.cache_dir,
                checkpoint_path=args.checkpoint,
                out_artifacts_dir=args.out_dir,
                device=resolve_device(args.device),
            )
        print_window_benchmark_summary(report)
        print(f"\n[OK] Completed window & bradycardia benchmark in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}")
        return 0

