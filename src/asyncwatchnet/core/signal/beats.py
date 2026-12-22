"""QRS onset alignment, adaptive TP/PR baseline, virtual 8/10-lead reconstruction, Driver-Smith, and 3D VCG biophysics."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .dsp import FS

BEAT_LEN = 200


BEAT_ANCHOR = 50


VIRTUAL_BEAT_CHANNELS = 10  # [I, II, III, aVR, aVL, aVF, Virtual_V2, Virtual_V4, Raw_CR2, Raw_CR4]


ORDER_PHYS_DIM = 44


RLOCKED_MORPH_DIM = 78  # 76 + smith4_applicable + iso_tp_fallback_frac


BASE_PHYS_DIM = ORDER_PHYS_DIM + RLOCKED_MORPH_DIM  # 122


WATCH_3D_VCG_DIM = 28


TOTAL_PHYS_DIM = BASE_PHYS_DIM + WATCH_3D_VCG_DIM  # 122 (44 order + 78 onset-morph) + 28 VCG = 150


# Exact index of binary `hl4` indicator (`log1p(hl4*3)`) inside `phys_122` / `phys_150`.
# Must match `raw_78` layout below (`ORDER_PHYS_DIM + 62 = 106`).
HL4_PHYS_IDX = ORDER_PHYS_DIM + 62

# Exact indices of the 31 Lead-4-gated features inside `phys_122` / `phys_150`
# (identically 0.0 whenever `has_lead4 == 0`; excludes `HL4_PHYS_IDX = 106`, which is bypassed separately).
LEAD4_GATED_PHYS_INDICES: Tuple[int, ...] = (
    # ord_44 (13): rms[3], ptp[3], st_up[3], st_dn[3], sgarb_up[3], sgarb_dn[3],
    # st_t_ratio[3], r_dom[3], r_prog_ord, st_cr4_vs_iii, st_cr4_vs_cr2, conc4_up, st_signed[3]
    3, 7, 11, 15, 19, 23, 27, 31, 36, 37, 38, 39, 43,
    # rlocked_78 (18, offset by ORDER_PHYS_DIM = 44):
    # v_st60[7], st_convexity[7], st_slope_sel[3], j_notch[7], st_t_ratio8[7], q_frac8[7],
    # qrs_w_sel[3], v_tw_signed8[7], rl_recip_lat_inf, hr_bpm_4[3], smith4_score,
    # smith4_applicable, r_prog_v4_v2, r_amp8[7], term_distort_v4, ste60_v4_minus_v2,
    # tw_v4_minus_v2, lead_sqi[3]
    51, 59, 63, 68, 73, 79, 83, 90, 97, 102, 108, 109, 110, 111, 114, 115, 116, 121,
)


def _detect_j_idx_from_b8(b8: torch.Tensor, valid8: torch.Tensor) -> torch.Tensor:
    """Detect J-point sample indices `(B, 8)` from QRS-onset-aligned beats without hard-capping wide QRS.

    Searches `[Q_on + 14 .. Q_on + 50]` (`56 .. 200 ms`) using a 5-sample (`20 ms`) forward rolling max of `|dV/dt|`
    so single-sample R-peak, S-trough, or LBBB M-notch zero-slope crossings never prematurely clamp J-point to `60 ms`.
    Uses `j_search_len` (outside `[0 .. j_search_len - 1]`) as the non-matching sentinel for `amin`, only falling back
    to `10` (`96 ms`) when no quiet window exists.
    """
    d1 = F.pad(b8[:, :, 2:] - b8[:, :, :-2], (1, 1), mode="replicate").abs()
    qrs_slope_peak = d1[:, :, BEAT_ANCHOR : BEAT_ANCHOR + 42].amax(dim=-1, keepdim=True).clamp(min=0.02)
    d1_roll = F.max_pool1d(F.pad(d1, (0, 4), mode="replicate"), kernel_size=5, stride=1)
    j_search_st = BEAT_ANCHOR + 14
    j_search_len = 36
    j_cand_slope = d1_roll[:, :, j_search_st : j_search_st + j_search_len]
    is_quiet_j = j_cand_slope < (0.14 * qrs_slope_peak)
    j_rel_grid = torch.arange(j_search_len, device=b8.device, dtype=torch.int64).view(1, 1, j_search_len)
    j_off = torch.where(is_quiet_j, j_rel_grid, torch.full_like(j_rel_grid, j_search_len)).amin(dim=-1)
    j_off = torch.where(is_quiet_j.any(dim=-1), j_off, torch.full_like(j_off, 10))
    return (j_search_st + j_off).clamp(BEAT_ANCHOR + 15, BEAT_ANCHOR + 48)


def _soft_sqi_weight(lead_sqi: torch.Tensor, sqi_thresh: float = 0.35, half_width: float = 0.125) -> torch.Tensor:
    """Continuous linear SQI ramp (`0.0` below `sqi_thresh - half_width`, `1.0` above `sqi_thresh + half_width`)."""
    lo = float(sqi_thresh) - float(half_width)
    span = max(2.0 * float(half_width), 1e-6)
    return ((lead_sqi - lo) / span).clamp(0.0, 1.0)


def reconstruct_virtual_8lead_beats(
    med4: torch.Tensor,
    lead_sqi: torch.Tensor,
    has_lead4: torch.Tensor,
    sqi_thresh: float = 0.35,
) -> torch.Tensor:
    """Reconstruct synchronized 10-ch `[I, II, III, aVR, aVL, aVF, V2, V4, CR2, CR4]` beats `(B, 10, L)` in physical mV."""
    hl4 = has_lead4.float().view(-1, 1)
    valid = _soft_sqi_weight(lead_sqi, sqi_thresh=sqi_thresh)
    v_i = valid[:, 0:1].unsqueeze(-1)
    v_iii = valid[:, 1:2].unsqueeze(-1)
    v_cr2 = valid[:, 2:3].unsqueeze(-1)
    v_cr4 = (valid[:, 3:4] * hl4).unsqueeze(-1)
    v_limb = v_i * v_iii
    v_v2 = v_limb * v_cr2
    v_v4 = v_limb * v_cr4

    b_i = med4[:, 0:1, :] * v_i
    b_iii = med4[:, 1:2, :] * v_iii
    b_cr2 = med4[:, 2:3, :] * v_cr2
    b_cr4 = med4[:, 3:4, :] * v_cr4

    b_ii = (b_i + b_iii) * v_limb
    b_avr = -(b_i + 0.5 * b_iii) * v_limb
    b_avl = 0.5 * (b_i - b_iii) * v_limb
    b_avf = (b_iii + 0.5 * b_i) * v_limb
    b_v2 = (b_cr2 - (2.0 * b_i + b_iii) / 3.0) * v_v2
    b_v4 = (b_cr4 - (2.0 * b_i + b_iii) / 3.0) * v_v4

    return torch.cat([b_i, b_ii, b_iii, b_avr, b_avl, b_avf, b_v2, b_v4, b_cr2, b_cr4], dim=1)


def extract_shift_invariant_biophysical_features(
    x4: torch.Tensor,
    has_lead4: torch.Tensor,
) -> torch.Tensor:
    """Compute 44 exact 0-ULP shift-invariant 4-lead mV order-statistic features `(B, 44)` (Lead 4 strictly masked when absent)."""
    hl4 = has_lead4.float().view(-1, 1)
    xf = x4.float().clone()
    xf[:, 3:4, :] = xf[:, 3:4, :] * hl4.unsqueeze(-1)
    t_len = int(xf.shape[-1])
    xf = xf - xf.mean(dim=-1, keepdim=True)
    rms = torch.sqrt((xf * xf).mean(dim=-1) + 1e-6)

    xs = torch.sort(xf, dim=-1).values

    def _q(frac: float) -> torch.Tensor:
        idx = min(max(round(frac * (t_len - 1)), 0), t_len - 1)
        return xs[:, :, idx]

    p02, p15, p50, p80, p85, p92, p98 = _q(0.02), _q(0.15), _q(0.50), _q(0.80), _q(0.85), _q(0.92), _q(0.98)
    r_amp = p98 - p50
    ptp = (p98 - p02).clamp(min=0.05)
    st_up = (p85 - p50).clamp(min=0.0)
    st_dn = (p50 - p15).clamp(min=0.0)
    st_signed = st_up - st_dn
    sgarb_up = st_up / (ptp + 0.15)
    sgarb_dn = st_dn / (ptp + 0.15)
    st_t_ratio = (p80 - p50).clamp(min=0.0) / ((p92 - p50).clamp(min=0.0) + 0.05)
    r_dom = r_amp.clamp(min=0.0) / (ptp + 0.05)

    mask4 = torch.cat([torch.ones((xf.shape[0], 3), device=xf.device), hl4], dim=-1)
    rms = rms * mask4
    ptp_m = (p98 - p02) * mask4
    st_up = st_up * mask4
    st_dn = st_dn * mask4
    st_signed = st_signed * mask4
    sgarb_up = sgarb_up * mask4
    sgarb_dn = sgarb_dn * mask4
    st_t_ratio = st_t_ratio * mask4
    r_dom = r_dom * mask4

    st3_signed = st_signed[:, :3]
    st3_up = st_up[:, :3]
    conc3_signed = st3_signed.amin(dim=-1, keepdim=True)
    conc3_up = st3_up.amin(dim=-1, keepdim=True)
    recip3_span = st3_up.amax(dim=-1, keepdim=True) - st3_signed.amin(dim=-1, keepdim=True)
    conc3_ratio = conc3_up / (st3_up.amax(dim=-1, keepdim=True) + 0.03)

    r_prog_ord = ((r_amp[:, 3:4] - r_amp[:, 2:3]) / (ptp[:, 2:3] + 0.15)) * hl4
    st_cr4_vs_iii = (st_signed[:, 3:4] - st_signed[:, 1:2]) * hl4
    st_cr4_vs_cr2 = (st_signed[:, 3:4] - st_signed[:, 2:3]) * hl4
    conc4_up = torch.minimum(conc3_up, st_up[:, 3:4]) * hl4

    raw_44 = torch.cat(
        [
            rms,
            ptp_m,
            st_up,
            st_dn,
            sgarb_up,
            sgarb_dn,
            st_t_ratio,
            r_dom,
            conc3_signed,
            conc3_up,
            recip3_span,
            conc3_ratio,
            r_prog_ord,
            st_cr4_vs_iii,
            st_cr4_vs_cr2,
            conc4_up,
            st_signed,
        ],
        dim=-1,
    )
    return torch.sign(raw_44) * torch.log1p(torch.abs(raw_44) * 3.0)


def compute_driver_smith(
    v_st60_8: torch.Tensor,
    qtc_b_ms: torch.Tensor,
    qrs_ptp8: torch.Tensor,
    r_amp8: torch.Tensor,
    s_amp8: torch.Tensor,
    qrs_width_ms: torch.Tensor,
    st_convexity_8: torch.Tensor,
    valid8: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute applicability-gated Driver-Smith 4-variable LAD-OMI vs. BER score using interpolated Virtual V3.

    Driver & Smith (2017) derived the `1.062` STE60 coefficient strictly for `V3`, not `V2`. Plugging raw
    `STE60_V2` into the `V3` slot inflates benign early repolarization scores (`+1.38` pts in healthy males),
    so we interpolate `Virtual_V3 = 0.5 * (V2 + V4)` when both V2 & V4 are active, and exclude wide QRS
    (`>= 120 ms` LBBB/RBBB/paced), LVH, and overt convex ST elevation.

    Returns:
      - `smith4_gated`:      `(B, 1)` scaled score (`(raw - 18.2)/5.0 * applicable`)
      - `smith4_applicable`: `(B, 1)` binary float in `{0.0, 1.0}`
      - `ste60_v3_virt_mm`:  `(B, 1)` interpolated Virtual V3 ST60 in mm
    """
    v_v2 = valid8[:, 6:7]
    v_v4 = valid8[:, 7:8]
    v_v2_v4 = (v_v2 > 0.5) & (v_v4 > 0.5)

    # Virtual V3 interpolation (midway between V2 and V4 — never raw STE60_V2!)
    ste60_v3_virt_mm = 10.0 * 0.5 * (v_st60_8[:, 6:7] + v_st60_8[:, 7:8])
    qrs_v2_mm = 10.0 * qrs_ptp8[:, 6:7]
    r_v4_mm = 10.0 * r_amp8[:, 7:8]

    # Applicability exclusions:
    #   (a) Wide QRS (LBBB / RBBB / ventricular pacing): max active QRS >= 120 ms
    max_qrs_ms = (qrs_width_ms * valid8).amax(dim=-1, keepdim=True)
    is_narrow_qrs = max_qrs_ms < 120.0
    #   (b) Voltage LVH exclusion: Sokolow-Lyon proxy (S_V2 + R_V4 >= 3.5 mV) or Cornell limb proxy (R_aVL >= 1.1 mV)
    lvh_sokolow = (s_amp8[:, 6:7] + r_amp8[:, 7:8]) >= 3.5
    lvh_avl = (r_amp8[:, 4:5] >= 1.1) & (valid8[:, 4:5] > 0.5)
    is_not_lvh = (~lvh_sokolow) & (~lvh_avl)
    #   (c) Overt upward-convex ST bowing (tombstone STEMI): Driver-Smith only applies to subtle concave/straight STE
    ant_conv = 0.5 * (st_convexity_8[:, 6:7] + st_convexity_8[:, 7:8])
    is_not_convex = ~((ant_conv > 0.08) & (ste60_v3_virt_mm >= 1.0))

    applicable = (v_v2_v4 & is_narrow_qrs & is_not_lvh & is_not_convex).float()
    smith4_raw = (
        0.052 * qtc_b_ms.unsqueeze(-1)
        - 0.151 * qrs_v2_mm
        - 0.268 * r_v4_mm
        + 1.062 * ste60_v3_virt_mm
        - 18.2
    ) / 5.0
    smith4_gated = smith4_raw * applicable
    return smith4_gated, applicable, ste60_v3_virt_mm * v_v2_v4.float()


@torch.no_grad()
def detect_qrs_onset_anchors_gpu(
    c: torch.Tensor,
    top_pos: torch.Tensor,
    valid_peaks: torch.Tensor,
    lookback_samples: int = 36,
) -> torch.Tensor:
    """Locate earliest ventricular depolarization onset (`Q_on`) preceding each detected QRS slope-energy peak.

    Locking each sequentially acquired lead independently to its own slope/amplitude peak introduces up to `+24 ms`
    inter-lead intrinsicoid skew in LBBB (`EP3973875B1 [0070]`), corrupting pointwise algebraic WCT subtraction
    (`V_k = CR_k - WCT`). Anchoring every lead to earliest **QRS onset** (the last 20 ms quiet PR segment
    immediately preceding sustained ventricular depolarization) aligns leads to a common physiological start point
    even in wide-QRS/M-notched bundle branch blocks.
    """
    n_tot, t_len = c.shape
    k_max = top_pos.shape[1]

    # Sharp 8 ms squared slope energy `(c[t+1] - c[t-1])^2` with 12 ms boxcar smoothing
    cdiff_f = F.pad(c[:, 2:] - c[:, :-2], (1, 1), mode="replicate")
    en_fine = F.avg_pool1d(F.pad((cdiff_f * cdiff_f).unsqueeze(1), (1, 1), mode="replicate"), kernel_size=3, stride=1).squeeze(1)

    # Gather lookback window `[r_t - lookback_samples .. r_t + 8]` around each peak
    win_len = lookback_samples + 9
    rel = torch.arange(-lookback_samples, 9, device=c.device, dtype=torch.int64).view(1, 1, win_len)
    g_idx = (top_pos.unsqueeze(-1) + rel).clamp(0, t_len - 1)
    e_win = torch.gather(en_fine.unsqueeze(1).expand(-1, k_max, -1), dim=2, index=g_idx)  # (N, K, win_len)

    # Peak QRS slope energy inside the ventricular complex
    e_pk = e_win.amax(dim=-1, keepdim=True).clamp(min=1e-6)  # (N, K, 1)

    # A 5-sample (20 ms) rolling maximum stays HIGH across brief 1-2 sample LBBB M-notches,
    # and drops below 5% of e_pk ONLY on the truly quiet pre-QRS PR segment!
    e_flat = e_win.reshape(n_tot * k_max, 1, win_len)
    roll_max5 = F.max_pool1d(F.pad(e_flat, (4, 0), mode="replicate"), kernel_size=5, stride=1).reshape(n_tot, k_max, win_len)

    # Search strictly before the peak center (`idx < lookback_samples`)
    pre_len = lookback_samples
    is_quiet_pr = roll_max5[:, :, :pre_len] < (0.05 * e_pk)  # (N, K, pre_len)
    pos_grid = torch.arange(pre_len, device=c.device, dtype=torch.int64).view(1, 1, pre_len)
    # Latest quiet PR sample strictly before QRS depolarization starts
    last_quiet_rel = torch.where(is_quiet_pr, pos_grid, torch.full_like(pos_grid, -1)).amax(dim=-1)  # (N, K)
    has_quiet = last_quiet_rel >= 0

    # Onset is the first sample immediately after the last quiet PR sample; fallback: `r_t - 6` (-24 ms)
    onset_offset = torch.where(has_quiet, (last_quiet_rel + 1) - lookback_samples, torch.full_like(last_quiet_rel, -6))
    onset_offset = onset_offset.clamp(-lookback_samples + 2, -1)
    q_on_pos = torch.where(valid_peaks, (top_pos + onset_offset).clamp(0, t_len - 1), top_pos)
    return q_on_pos


@torch.no_grad()
def compute_adaptive_isoelectric_baseline_gpu(
    beats_raw: torch.Tensor,
    rr_med_flat: torch.Tensor,
    anchor: int = BEAT_ANCHOR,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute adaptive QRS-onset-anchored PR / minimum-variance diastolic TP isoelectric baseline.

    Because `anchor = 50` is anchored at QRS onset (`Q_on`), `I_PR = [Q_on - 10 : Q_on - 2]` (`[-40, -8 ms]`)
    never enters wide QRS (`>= 120 ms`), and we automatically switch to the quietest minimum-variance diastolic
    TP plateau whenever PR has elevated noise (AFib), PR-vs-TP shift (`|PR - TP| > 0.04 mV`, pericarditis), or
    wide QRS (`>= 120 ms`).

    Returns:
      - `iso_ref`:      `(N, K, 1)` selected isoelectric voltage per beat
      - `pr_minus_tp`:  `(N, K)` explicit `PR - TP` Spodick pericarditis feature
      - `used_tp_mask`: `(N, K)` float in `{0.0, 1.0}` indicating TP-plateau fallback activation
    """
    _n_tot, _k_max, beat_len = beats_raw.shape
    # Candidate 1: Strictly pre-QRS PR segment `[Q_on - 10 : Q_on - 2]` (-40 ms .. -8 ms)
    pr_seg = beats_raw[:, :, anchor - 10 : anchor - 2]  # (N, K, 8)
    pr_mean = pr_seg.mean(dim=-1)
    pr_std = pr_seg.std(dim=-1)

    # Candidate 2a/2b: Pre-P diastolic TP segments `[2:12]` & `[12:22]` (-192 .. -112 ms)
    tp_pre1 = beats_raw[:, :, 2:12]
    tp_pre2 = beats_raw[:, :, 12:22]
    tp1_mean, tp1_std = tp_pre1.mean(dim=-1), tp_pre1.std(dim=-1)
    tp2_mean, tp2_std = tp_pre2.mean(dim=-1), tp_pre2.std(dim=-1)
    use_tp2 = tp2_std < tp1_std
    tp_best_mean = torch.where(use_tp2, tp2_mean, tp1_mean)
    tp_best_std = torch.where(use_tp2, tp2_std, tp1_std)

    # Candidate 3: Late post-T diastolic TP segment `[176:196]` (+504 .. +584 ms) when RR >= 0.90 s
    # and amplitude agrees with pre-P TP (< 0.08 mV) to avoid prolonged-QT T-wave tails or U-waves.
    if beat_len >= 196:
        tp_late = beats_raw[:, :, 176:196]
        tp3_mean, tp3_std = tp_late.mean(dim=-1), tp_late.std(dim=-1)
        can_use_late = (
            (rr_med_flat.unsqueeze(-1) >= 0.90)
            & (tp3_std < tp_best_std)
            & ((tp3_mean - tp_best_mean).abs() < 0.08)
        )
        tp_best_mean = torch.where(can_use_late, tp3_mean, tp_best_mean)
        tp_best_std = torch.where(can_use_late, tp3_std, tp_best_std)

    pr_minus_tp = (pr_mean - tp_best_mean).clamp(-2.0, 2.0)

    # Preliminary wide-QRS check directly on raw beat (`dV/dt` energy remaining elevated > 120 ms = 30 samples past Q_on)
    d1_raw = F.pad(beats_raw[:, :, 2:] - beats_raw[:, :, :-2], (1, 1), mode="replicate").abs()
    qrs_peak_d1 = d1_raw[:, :, anchor : anchor + 40].amax(dim=-1).clamp(min=0.02)
    late_qrs_d1 = d1_raw[:, :, anchor + 30 : anchor + 42].amax(dim=-1)
    is_wide_qrs = late_qrs_d1 > (0.22 * qrs_peak_d1)

    # Switch to quiet diastolic TP plateau for AFib/noisy PR, pericarditis PR depression, or wide QRS!
    pr_noisy = pr_std > (1.5 * tp_best_std + 0.015)
    pr_shifted = pr_minus_tp.abs() > 0.04
    use_tp = pr_noisy | pr_shifted | is_wide_qrs

    iso_ref = torch.where(use_tp, tp_best_mean, pr_mean).unsqueeze(-1)
    return iso_ref, pr_minus_tp, use_tp.float()


@torch.no_grad()
def extract_base_beats_and_features_gpu(
    x4: torch.Tensor,
    has_lead4: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-vectorized V3 beat extraction (`BEAT_LEN=200`, QRS-onset anchor, adaptive PR/TP, gated Driver-Smith V3).

    Returns:
      - `beats_10`: `(B, 10, 200)` synchronized Virtual 8-Lead + Raw `[CR2, CR4]` median beats in physical mV
      - `lead_sqi`: `(B, 4)` per-lead Beat-Consistency SQI (`lead 3 == 0` when `has_lead4 == 0`)
      - `phys_122`: `(B, 122)` biophysical features (`44` order-stat + `78` onset-locked cues incl. gated Driver-Smith V3)
    """
    bsz, n_ch, t_len = x4.shape
    assert n_ch == 4, f"Expected 4-channel x4 `(B, 4, T)`, got shape {tuple(x4.shape)}"
    hl4 = (
        torch.ones((bsz,), dtype=torch.float32, device=x4.device)
        if has_lead4 is None
        else has_lead4.float().view(bsz)
    )

    x_clean = x4.float().clone()
    x_clean[:, 3, :] = x_clean[:, 3, :] * hl4.unsqueeze(-1)
    flat = x_clean.reshape(bsz * n_ch, 1, t_len)

    # 1. Gentle baseline detrend (~1.0 s moving average)
    pad_tr = min(125, max(t_len // 4, 1))
    k_tr = 2 * pad_tr + 1
    trend = F.avg_pool1d(F.pad(flat, (pad_tr, pad_tr), mode="replicate"), kernel_size=k_tr, stride=1)
    c = (flat - trend).squeeze(1)  # (N, T)

    # 2. Polarity-invariant ventricular slope-energy detection + 220 ms refractory NMS
    cdiff = F.pad(c[:, 4:] - c[:, :-4], (2, 2), mode="replicate")
    en = F.avg_pool1d(F.pad((cdiff * cdiff).unsqueeze(1), (5, 5), mode="replicate"), kernel_size=11, stride=1).squeeze(1)

    en_sorted = torch.sort(en, dim=-1).values
    q96 = en_sorted[:, round(0.96 * max(t_len - 1, 1))].unsqueeze(-1)
    thr = torch.clamp(0.24 * q96, min=1e-5)

    t_idx = torch.arange(t_len, device=x4.device, dtype=torch.float32).unsqueeze(0)
    en_tie = en + t_idx * 1e-11
    local_max = F.max_pool1d(F.pad(en_tie.unsqueeze(1), (55, 55), mode="replicate"), kernel_size=111, stride=1).squeeze(1)

    # Initial broad margin so QRS onset walkback stays strictly inside the buffer
    post_len = BEAT_LEN - BEAT_ANCHOR  # 150 samples (600 ms)
    init_margin = (t_idx >= float(BEAT_ANCHOR + 4)) & (t_idx < float(max(t_len - post_len + 28, BEAT_ANCHOR + 5)))
    is_peak = (en_tie >= local_max) & (en > thr) & init_margin

    k_max = min(12, max(t_len // 60, 4))
    peak_scores = torch.where(is_peak, en, torch.full_like(en, -1.0))
    top_vals, top_pos = torch.topk(peak_scores, k=k_max, dim=-1)
    valid_peaks = top_vals > 0.0

    # Walk back from each peak to earliest ventricular depolarization onset (`Q_on`)
    q_on_pos = detect_qrs_onset_anchors_gpu(c, top_pos, valid_peaks, lookback_samples=36)
    # Enforce strict full-window boundary validity on the QRS-onset anchor
    valid_peaks = valid_peaks & (q_on_pos >= BEAT_ANCHOR) & ((q_on_pos + post_len) <= t_len)
    n_valid = valid_peaks.sum(dim=-1)
    nv_clamped = n_valid.clamp(min=1)

    # 3. Extract Heart Rate (median RR in s) & RR CV from chronologically sorted QRS onsets
    pos_for_sort = torch.where(valid_peaks, q_on_pos, torch.full_like(q_on_pos, t_len + 10000))
    sorted_pos = torch.sort(pos_for_sort, dim=-1).values
    rr_diffs = (sorted_pos[:, 1:] - sorted_pos[:, :-1]).float() / float(FS)
    idx_k = torch.arange(k_max - 1, device=x4.device).unsqueeze(0)
    rr_valid = (idx_k < (n_valid - 1).unsqueeze(-1)) & (rr_diffs >= 0.24) & (rr_diffs <= 2.40)
    n_rr = rr_valid.sum(dim=-1)
    n_rr_clamped = n_rr.clamp(min=1)

    rr_inf = torch.where(rr_valid, rr_diffs, torch.full_like(rr_diffs, 1e6))
    rr_s = torch.sort(rr_inf, dim=-1).values
    rr_mid_lo = ((n_rr_clamped - 1) // 2).unsqueeze(-1)
    rr_mid_hi = (n_rr_clamped // 2).unsqueeze(-1)
    rr_med_flat = 0.5 * (torch.gather(rr_s, 1, rr_mid_lo) + torch.gather(rr_s, 1, rr_mid_hi)).squeeze(-1)
    rr_default = torch.where(n_valid == 1, torch.full_like(rr_med_flat, 1.20), torch.full_like(rr_med_flat, 0.85))
    rr_med_flat = torch.where(n_rr >= 1, rr_med_flat.clamp(0.30, 2.00), rr_default)

    rr_sum = torch.where(rr_valid, rr_diffs, torch.zeros_like(rr_diffs)).sum(dim=-1)
    rr_mean = torch.where(n_rr >= 1, rr_sum / n_rr_clamped.float(), rr_default)
    rr_var = torch.where(rr_valid, (rr_diffs - rr_mean.unsqueeze(-1)) ** 2, torch.zeros_like(rr_diffs)).sum(dim=-1) / n_rr_clamped.float()
    rr_cv_flat = torch.where(n_rr >= 2, (torch.sqrt(rr_var + 1e-6) / (rr_mean + 1e-4)).clamp(0.0, 1.5), torch.zeros_like(rr_var))

    # 4. Gather 800 ms beats (`200` samples anchored at `Q_on = 50`) + adaptive PR/TP baseline
    rel_beat = torch.arange(-BEAT_ANCHOR, BEAT_LEN - BEAT_ANCHOR, device=x4.device, dtype=torch.int64).view(1, 1, BEAT_LEN)
    gather_idx = (q_on_pos.unsqueeze(-1) + rel_beat).clamp(0, t_len - 1)
    beats_raw = torch.gather(c.unsqueeze(1).expand(-1, k_max, -1), dim=2, index=gather_idx)  # (N, K, 200)

    iso_ref, pr_minus_tp_beats, used_tp_beats = compute_adaptive_isoelectric_baseline_gpu(
        beats_raw, rr_med_flat, anchor=BEAT_ANCHOR
    )
    beats = beats_raw - iso_ref

    inf_pos = torch.where(valid_peaks.unsqueeze(-1), beats, torch.full_like(beats, 1e9))
    s_asc = torch.sort(inf_pos, dim=1).values
    mid_lo = ((nv_clamped - 1) // 2).view(-1, 1, 1).expand(-1, 1, BEAT_LEN)
    mid_hi = (nv_clamped // 2).view(-1, 1, 1).expand(-1, 1, BEAT_LEN)
    med_flat = 0.5 * (torch.gather(s_asc, 1, mid_lo) + torch.gather(s_asc, 1, mid_hi)).squeeze(1)

    pr_minus_tp_masked = torch.where(valid_peaks, pr_minus_tp_beats, torch.zeros_like(pr_minus_tp_beats))
    pr_minus_tp_flat = (pr_minus_tp_masked.sum(dim=-1) / nv_clamped.float()).clamp(-2.0, 2.0)
    used_tp_masked = torch.where(valid_peaks, used_tp_beats, torch.zeros_like(used_tp_beats))
    used_tp_frac_flat = (used_tp_masked.sum(dim=-1) / nv_clamped.float()).clamp(0.0, 1.0)

    # Bradycardia-safe single-beat preservation (`n_valid == 1` when QRS SNR over quiet baseline is clean)
    qrs_ptp_flat = med_flat[:, BEAT_ANCHOR : BEAT_ANCHOR + 42].amax(dim=-1) - med_flat[:, BEAT_ANCHOR : BEAT_ANCHOR + 42].amin(dim=-1)
    base_std_flat = med_flat[:, 4:24].std(dim=-1) + 0.02
    # Intentional safety design: cap single-beat bradycardia SQI at 0.76 (below the 4L strip floor of 0.80 /
    # fallback threshold of 0.82) so clean single-beat 2.5 s 4L strips automatically extend to 5.0 s fallback,
    # ensuring >= 2 beats and true beat-to-beat consistency verification rather than trusting an isolated beat.
    single_beat_sqi = (qrs_ptp_flat / (base_std_flat * 10.0)).clamp(0.0, 0.76)
    single_beat_ok = (n_valid == 1) & (single_beat_sqi >= 0.36)

    has_usable = (n_valid >= 2) | single_beat_ok
    med_flat = torch.where(has_usable.unsqueeze(-1), med_flat.clamp(-10.0, 10.0), torch.zeros_like(med_flat))

    # Beat-consistency correlation SQI over ventricular QRST window `[anchor - 8 .. anchor + 112]` (`480 ms`)
    sqi_st, sqi_ed = BEAT_ANCHOR - 8, BEAT_ANCHOR + 112
    m_sub = med_flat[:, sqi_st:sqi_ed]
    b_sub = beats[:, :, sqi_st:sqi_ed]
    m_zero = m_sub - m_sub.mean(dim=-1, keepdim=True)
    b_zero = b_sub - b_sub.mean(dim=-1, keepdim=True)
    m_norm = torch.sqrt((m_zero * m_zero).sum(dim=-1, keepdim=True) + 1e-6)
    b_norm = torch.sqrt((b_zero * b_zero).sum(dim=-1) + 1e-6)
    corrs = ((b_zero * m_zero.unsqueeze(1)).sum(dim=-1) / (m_norm * b_norm + 1e-6)).clamp(-1.0, 1.0)
    corrs_masked = torch.where(valid_peaks, corrs, torch.zeros_like(corrs))
    multi_sqi = (corrs_masked.sum(dim=-1) / nv_clamped.float()).clamp(0.0, 1.0)
    lead_sqi_flat = torch.where(
        n_valid >= 2,
        multi_sqi,
        torch.where(single_beat_ok, single_beat_sqi, torch.zeros_like(multi_sqi)),
    )

    med4 = med_flat.view(bsz, n_ch, BEAT_LEN)
    lead_sqi = lead_sqi_flat.view(bsz, n_ch)
    lead_sqi = torch.cat([lead_sqi[:, :3], lead_sqi[:, 3:4] * hl4.unsqueeze(-1)], dim=-1)
    med4 = torch.cat([med4[:, :3, :], med4[:, 3:4, :] * hl4.view(bsz, 1, 1)], dim=1)

    rr_med = rr_med_flat.view(bsz, n_ch)
    rr_cv = rr_cv_flat.view(bsz, n_ch)
    pr_minus_tp_4 = pr_minus_tp_flat.view(bsz, n_ch) * (lead_sqi >= 0.35).float()
    active_lead_count = (3.0 + hl4).unsqueeze(-1)
    used_tp_frac = (
        (used_tp_frac_flat.view(bsz, n_ch) * (lead_sqi >= 0.35).float()).sum(dim=-1, keepdim=True)
        / active_lead_count
    )

    # 5. Synchronized Virtual 8-Lead + Raw Chest Fail-Safe Stack `(B, 10, 200)`
    beats_10 = reconstruct_virtual_8lead_beats(med4, lead_sqi, hl4, sqi_thresh=0.35)
    b8 = beats_10[:, :8, :]  # [I, II, III, aVR, aVL, aVF, V2, V4]
    valid4 = _soft_sqi_weight(lead_sqi, sqi_thresh=0.35)
    v_limb = valid4[:, 0:1] * valid4[:, 1:2]
    v_v2 = v_limb * valid4[:, 2:3]
    v_v4 = v_limb * valid4[:, 3:4] * hl4.unsqueeze(-1)
    valid8 = torch.cat(
        [valid4[:, 0:1], v_limb, valid4[:, 1:2], v_limb, v_limb, v_limb, v_v2, v_v4],
        dim=-1,
    )

    # 6. Dynamic J-point & QRS width anchored from Q_on = BEAT_ANCHOR = 50 (covers narrow AND wide >= 120 ms QRS!)
    j_idx = _detect_j_idx_from_b8(b8, valid8)  # (B, 8)
    q_onset_idx = torch.full_like(j_idx, BEAT_ANCHOR)
    qrs_width_ms = (j_idx - q_onset_idx).float() * (1000.0 / float(FS)) * valid8

    def _gather_window_mean(arr: torch.Tensor, center_idx: torch.Tensor, half_w: int = 2) -> torch.Tensor:
        acc = torch.zeros_like(center_idx, dtype=torch.float32)
        for o in range(-half_w, half_w + 1):
            idx_c = (center_idx + o).clamp(0, BEAT_LEN - 1).unsqueeze(-1)
            acc = acc + torch.gather(arr, dim=-1, index=idx_c).squeeze(-1)
        return acc / float(2 * half_w + 1)

    v_j8 = _gather_window_mean(b8, j_idx, half_w=2) * valid8
    v_st60_8 = _gather_window_mean(b8, j_idx + 15, half_w=2) * valid8
    v_st100_8 = _gather_window_mean(b8, j_idx + 25, half_w=2) * valid8

    # 7. Full-Range Unclipped T-wave Apex, J-to-T Convexity, and Accurate Resting Bazett QTcB
    rr_mean_strip = ((rr_med * valid4).sum(dim=-1) / valid4.sum(dim=-1).clamp(min=1.0)).clamp(0.35, 1.80)
    # Cover QT intervals up to ~580 ms (`+145` samples post Q_on -> sample 195 < 200!)
    qt_end_idx = (BEAT_ANCHOR + (115.0 * torch.sqrt(rr_mean_strip)).long()).clamp(BEAT_ANCHOR + 60, BEAT_LEN - 3)
    beat_ar = torch.arange(BEAT_LEN, device=x4.device, dtype=torch.int64).view(1, 1, BEAT_LEN)
    tw_mask = (beat_ar >= (j_idx.unsqueeze(-1) + 12)) & (beat_ar <= qt_end_idx.view(bsz, 1, 1))
    b8_tw_abs = torch.where(tw_mask, b8.abs(), torch.full_like(b8, -1.0))
    tw_idx = torch.argmax(b8_tw_abs, dim=-1).clamp(BEAT_ANCHOR + 28, BEAT_LEN - 6)
    v_tw_signed8 = torch.gather(b8, dim=-1, index=tw_idx.unsqueeze(-1)).squeeze(-1) * valid8

    tw_peak_abs = v_tw_signed8.abs().clamp(min=0.05).unsqueeze(-1)
    post_tw_mask = (beat_ar >= (tw_idx.unsqueeze(-1) + 4)) & (beat_ar <= (qt_end_idx.view(bsz, 1, 1) + 8).clamp(max=BEAT_LEN - 1))
    is_t_end = post_tw_mask & (b8.abs() <= (0.15 * tw_peak_abs))
    t_end_idx = torch.where(
        is_t_end,
        beat_ar.expand(bsz, 8, BEAT_LEN),
        torch.full((bsz, 8, BEAT_LEN), BEAT_LEN - 2, device=x4.device, dtype=torch.int64),
    ).amin(dim=-1)
    has_t_end = is_t_end.any(dim=-1)
    t_end_idx = torch.where(has_t_end, t_end_idx, (tw_idx + 18).clamp(max=BEAT_LEN - 1))
    qt_ms_8 = ((t_end_idx - q_onset_idx).float() * (1000.0 / float(FS))).clamp(220.0, 600.0)
    qt_ms_strip = (qt_ms_8 * valid8).sum(dim=-1) / valid8.sum(dim=-1).clamp(min=1.0)
    qtc_b_ms = (qt_ms_strip / torch.sqrt(rr_mean_strip.clamp(0.42, 1.35))).clamp(300.0, 600.0)

    mid_jt_idx = ((j_idx + tw_idx) // 2).clamp(BEAT_ANCHOR + 20, BEAT_LEN - 2)
    v_mid_jt = _gather_window_mean(b8, mid_jt_idx, half_w=2) * valid8
    st_convexity_8 = (v_mid_jt - 0.5 * (v_j8 + v_tw_signed8)) * valid8

    # 8. QRS Amplitudes, J-Notch, Terminal QRS Distortion, & Applicability-Gated Driver-Smith V3
    r_amp8 = b8[:, :, BEAT_ANCHOR : BEAT_ANCHOR + 42].amax(dim=-1).clamp(min=0.0) * valid8
    s_amp8 = (-b8[:, :, BEAT_ANCHOR + 4 : BEAT_ANCHOR + 48].amin(dim=-1)).clamp(min=0.0) * valid8
    q_amp8 = (-b8[:, :, BEAT_ANCHOR : BEAT_ANCHOR + 14].amin(dim=-1)).clamp(min=0.0) * valid8
    qrs_ptp8 = (r_amp8 + torch.maximum(s_amp8, q_amp8)).clamp(min=0.05)
    q_frac8 = (q_amp8 / (qrs_ptp8 + 0.05)) * valid8

    d2_all = F.pad(b8[:, :, 2:] - 2.0 * b8[:, :, 1:-1] + b8[:, :, :-2], (1, 1), mode="constant", value=0.0).abs()
    j_notch_acc = torch.zeros_like(v_j8)
    for ro in (-3, -2, -1, 0, 1, 2, 3):
        idx_c = (j_idx + ro).clamp(1, BEAT_LEN - 2).unsqueeze(-1)
        j_notch_acc = torch.maximum(j_notch_acc, torch.gather(d2_all, dim=-1, index=idx_c).squeeze(-1))
    j_notch8 = (j_notch_acc / (qrs_ptp8 + 0.10)) * valid8
    st_t_ratio8 = (v_st60_8.clamp(min=0.0) / (v_tw_signed8.abs() + 0.08)) * valid8

    term_distort_v2 = ((v_j8[:, 6:7] / (r_amp8[:, 6:7] + 0.08)) * torch.exp(-s_amp8[:, 6:7] * 8.0)) * v_v2
    term_distort_v4 = ((v_j8[:, 7:8] / (r_amp8[:, 7:8] + 0.08)) * torch.exp(-s_amp8[:, 7:8] * 8.0)) * v_v4

    smith4_score, smith4_applicable, _ = compute_driver_smith(
        v_st60_8=v_st60_8,
        qtc_b_ms=qtc_b_ms,
        qrs_ptp8=qrs_ptp8,
        r_amp8=r_amp8,
        s_amp8=s_amp8,
        qrs_width_ms=qrs_width_ms,
        st_convexity_8=st_convexity_8,
        valid8=valid8,
    )

    v_v2_v4 = v_v2 * v_v4
    r_prog_v4_v2 = (r_amp8[:, 7:8] / (r_amp8[:, 6:7] + 0.10)) * v_v2_v4
    ste60_v4_minus_v2 = (v_st60_8[:, 7:8] - v_st60_8[:, 6:7]) * v_v2_v4
    tw_v4_minus_v2 = (v_tw_signed8[:, 7:8] - v_tw_signed8[:, 6:7]) * v_v2_v4

    # 9. Reciprocal, Concordance, Spodick PR, & Heart-Rate Cues
    st_non_avr_6 = torch.cat([v_st60_8[:, 0:3], v_st60_8[:, 4:7]], dim=-1)
    st_non_avr_7 = torch.cat([st_non_avr_6, torch.where(v_v4 > 0.5, v_st60_8[:, 7:8], st_non_avr_6[:, 5:6])], dim=-1)
    rl_min_st60 = st_non_avr_7.amin(dim=-1, keepdim=True)
    rl_max_st60 = st_non_avr_7.amax(dim=-1, keepdim=True)
    rl_concordance = rl_min_st60.clamp(min=0.0) / (rl_max_st60.clamp(min=0.0) + 0.03)

    rl_recip_inf_avl = (0.5 * (v_st60_8[:, 2:3] + v_st60_8[:, 5:6]) - v_st60_8[:, 4:5]) * v_limb
    rl_recip_ant_inf = (v_st60_8[:, 6:7] - 0.5 * (v_st60_8[:, 2:3] + v_st60_8[:, 5:6])) * v_v2
    rl_recip_lat_inf = (v_st60_8[:, 7:8] - 0.5 * (v_st60_8[:, 2:3] + v_st60_8[:, 5:6])) * v_v4
    min_diff = torch.minimum(torch.minimum(v_st60_8[:, 0:1], v_st60_8[:, 1:2]), v_st60_8[:, 6:7])
    min_diff = torch.where(v_v4 > 0.5, torch.minimum(min_diff, v_st60_8[:, 7:8]), min_diff)
    rl_avr_vs_diffuse = (v_st60_8[:, 3:4] - min_diff) * v_v2

    pr_ii = (pr_minus_tp_4[:, 0:1] + pr_minus_tp_4[:, 1:2]) * v_limb
    pr_avr = -(pr_minus_tp_4[:, 0:1] + 0.5 * pr_minus_tp_4[:, 1:2]) * v_limb
    spodick_pr_diff = (pr_avr - pr_ii) * v_limb

    hr_bpm_4 = ((60.0 / rr_med) - 75.0) / 30.0 * valid4
    hr_mean_norm = ((60.0 / rr_mean_strip) - 75.0) / 30.0
    rr_cv_mean = (rr_cv * valid4).sum(dim=-1) / valid4.sum(dim=-1).clamp(min=1.0)
    sqi_min_3 = lead_sqi[:, :3].amin(dim=-1, keepdim=True)
    sqi_min = torch.where(hl4.unsqueeze(-1) > 0.5, torch.minimum(sqi_min_3, lead_sqi[:, 3:4]), sqi_min_3)

    qrs_w_sel = torch.cat([qrs_width_ms[:, [0, 2, 6, 7]] / 100.0, qrs_width_ms.amax(dim=-1, keepdim=True) / 100.0], dim=-1)
    st_slope_sel = v_st100_8[:, [0, 2, 6, 7]] - v_j8[:, [0, 2, 6, 7]]
    qtc_b_norm = ((qtc_b_ms - 410.0) / 50.0).unsqueeze(-1)

    raw_78 = torch.cat(
        [
            v_st60_8,                             # 8
            st_convexity_8,                       # 8
            st_slope_sel,                         # 4
            j_notch8[:, [0, 1, 2, 6, 7]],         # 5
            st_t_ratio8[:, [0, 1, 2, 6, 7]],      # 5
            q_frac8[:, [0, 1, 2, 5, 6, 7]],       # 6
            qrs_w_sel,                            # 5
            v_tw_signed8[:, [0, 1, 2, 4, 6, 7]],  # 6
            spodick_pr_diff,                      # 1
            rl_min_st60,                          # 1
            rl_max_st60,                          # 1
            rl_concordance,                       # 1
            rl_recip_inf_avl,                     # 1
            rl_recip_ant_inf,                     # 1
            rl_recip_lat_inf,                     # 1
            rl_avr_vs_diffuse,                    # 1
            hr_bpm_4,                             # 4
            hr_mean_norm.unsqueeze(-1),           # 1
            rr_cv_mean.unsqueeze(-1),             # 1
            sqi_min,                              # 1
            hl4.unsqueeze(-1),                    # 1
            qtc_b_norm,                           # 1
            smith4_score,                         # 1
            smith4_applicable,                    # 1 (explicit applicability indicator)
            r_prog_v4_v2,                         # 1
            r_amp8[:, 7:8],                       # 1
            qrs_ptp8[:, 6:7],                     # 1
            term_distort_v2,                      # 1
            term_distort_v4,                      # 1
            ste60_v4_minus_v2,                    # 1
            tw_v4_minus_v2,                       # 1
            used_tp_frac,                         # 1 (explicit adaptive TP-fallback fraction)
            lead_sqi,                             # 4 -> total = 78 exact!
        ],
        dim=-1,
    )
    rlocked_78 = torch.sign(raw_78) * torch.log1p(torch.abs(raw_78) * 3.0)
    ord_44 = extract_shift_invariant_biophysical_features(x_clean, hl4)
    phys_122 = torch.cat([ord_44, rlocked_78], dim=-1)
    return beats_10, lead_sqi, phys_122


def compute_watch_3d_vcg_features_gpu(
    b8: torch.Tensor,
    lead_sqi: torch.Tensor,
    has_lead4: torch.Tensor,
    j_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute 28 pure-250 Hz 3D Vectorcardiographic (VCG) features on GPU from 8-lead virtual median beats.

    Orthogonal Watch VCG Basis from `[I, II, III, aVR, aVL, aVF, V2, V4]` (anchor `Q_on = 50`):
      - `X = Lead I` (left-right)
      - `Y = Lead aVF` (superior-inferior)
      - `Z = 0.65 * V2 + 0.35 * V4` when `has_lead4 > 0.5` and `V4` is valid, else `Z = V2` (strict 0-ULP 3L invariance!)

    Returns `(B, 28)` finite float32 tensor:
      - QRS peak 3D vector `(x, y, z, mag, az, el)` [6]
      - J-point (`+12..+20`) 3D vector `(x, y, z, mag)` [4]
      - ST60 (`+18..+28`) 3D vector `(x, y, z, mag, az, el)` [6]
      - T-wave (`+40..+95`) 3D vector `(x, y, z, mag)` [4]
      - Spatial cosines: `cos(QRS, T)`, `cos(ST60, T)`, `cos(QRS, ST60)` [3]
      - Magnitude ratios: `||ST60||/||QRS||`, `||J||/||QRS||`, `||T||/||QRS||` [3]
      - 3D loop geometry via exact `3x3` covariance eigenvalues: QRS planarity & ST-T elongation [2]
    """
    bsz = b8.shape[0]
    hl4 = has_lead4.float().view(bsz)
    valid4 = (lead_sqi >= 0.35).float()
    v_limb = valid4[:, 0] * valid4[:, 1]
    v_v2 = v_limb * valid4[:, 2]
    v_v4 = v_limb * valid4[:, 3] * hl4
    v_vcg = (v_v2 > 0.5).float().view(bsz, 1)

    b8_f = b8.float()
    vx = b8_f[:, 0, :]  # Lead I
    vy = b8_f[:, 5, :]  # Lead aVF
    use_v4 = (v_v4 > 0.5).float().unsqueeze(-1)
    # Zero-ULP 3L isolation: when hl4==0, `b8[:, 7]` is multiplied by `0` via `torch.where`!
    vz = torch.where(use_v4 > 0.5, 0.65 * b8_f[:, 6, :] + 0.35 * b8_f[:, 7, :], b8_f[:, 6, :])
    vcg = torch.stack([vx, vy, vz], dim=1)  # (B, 3, 200)

    a = BEAT_ANCHOR
    qrs_mask: Optional[torch.Tensor] = None
    if j_idx is not None:
        # Wide-QRS-safe QRS, J-point, ST60, ST-T, & T-wave anchoring (strict 0-ULP 3L invariance: never read V4 when use_v4 == 0).
        j_c = torch.where(use_v4 > 0.5, torch.maximum(j_idx[:, 6:7], j_idx[:, 7:8]), j_idx[:, 6:7])
        j_c = j_c.clamp(a + 15, a + 48).unsqueeze(1)  # (B, 1, 1)
        qrs_seg = vcg[:, :, a : a + 48]  # [0 .. 192 ms], masked dynamically to [a .. j_c)
        qrs_ar = torch.arange(48, device=b8.device, dtype=torch.int64).view(1, 1, 48)
        qrs_mask = (qrs_ar < (j_c - a)).float()  # (B, 1, 48), >= 15 active samples
        j_off = torch.arange(-4, 4, device=b8.device, dtype=torch.int64).view(1, 1, 8)
        st_off = torch.arange(10, 20, device=b8.device, dtype=torch.int64).view(1, 1, 10)
        t_off = torch.arange(12, 72, device=b8.device, dtype=torch.int64).view(1, 1, 60)
        stt_off = torch.arange(4, 79, device=b8.device, dtype=torch.int64).view(1, 1, 75)
        j_g = (j_c + j_off).clamp(0, BEAT_LEN - 1).expand(bsz, 3, 8)
        st_g = (j_c + st_off).clamp(0, BEAT_LEN - 1).expand(bsz, 3, 10)
        t_g = (j_c + t_off).clamp(0, BEAT_LEN - 1).expand(bsz, 3, 60)
        stt_g = (j_c + stt_off).clamp(0, BEAT_LEN - 1).expand(bsz, 3, 75)
        j_seg = torch.gather(vcg, dim=2, index=j_g)
        st60_seg = torch.gather(vcg, dim=2, index=st_g)
        t_seg = torch.gather(vcg, dim=2, index=t_g)
        stt_seg = torch.gather(vcg, dim=2, index=stt_g)
    else:
        qrs_seg = vcg[:, :, a : a + 36]       # [0 .. 144 ms]
        j_seg = vcg[:, :, a + 12 : a + 20]    # [+48 .. +80 ms]
        st60_seg = vcg[:, :, a + 18 : a + 28] # [+72 .. +112 ms]
        t_seg = vcg[:, :, a + 40 : a + 95]    # [+160 .. +380 ms]
        stt_seg = vcg[:, :, a + 16 : a + 95]  # [+64 .. +380 ms]

    # Peak-magnitude QRS 3D vector (captures depolarization spatial axis cleanly across narrow & wide QRS)
    qrs_mag_t = torch.sqrt((qrs_seg * qrs_seg).sum(dim=1) + 1e-8)
    if qrs_mask is not None:
        qrs_mag_t = torch.where(qrs_mask.squeeze(1) > 0.5, qrs_mag_t, torch.full_like(qrs_mag_t, -1.0))
    qrs_pk_idx = qrs_mag_t.argmax(dim=-1)  # (B,)
    qrs_pk_gather = qrs_pk_idx.view(bsz, 1, 1).expand(bsz, 3, 1)
    qrs_v = torch.gather(qrs_seg, dim=2, index=qrs_pk_gather).squeeze(-1)  # (B, 3)

    # Peak-magnitude T-wave 3D vector
    t_mag_t = torch.sqrt((t_seg * t_seg).sum(dim=1) + 1e-8)
    t_pk_idx = t_mag_t.argmax(dim=-1)
    t_pk_gather = t_pk_idx.view(bsz, 1, 1).expand(bsz, 3, 1)
    t_v = torch.gather(t_seg, dim=2, index=t_pk_gather).squeeze(-1)

    j_v = j_seg.mean(dim=-1)
    st_v = st60_seg.mean(dim=-1)

    qrs_m = torch.sqrt((qrs_v * qrs_v).sum(dim=-1, keepdim=True) + 1e-6)
    j_m = torch.sqrt((j_v * j_v).sum(dim=-1, keepdim=True) + 1e-6)
    st_m = torch.sqrt((st_v * st_v).sum(dim=-1, keepdim=True) + 1e-6)
    t_m = torch.sqrt((t_v * t_v).sum(dim=-1, keepdim=True) + 1e-6)

    qrs_az = torch.atan2(qrs_v[:, 2:3], qrs_v[:, 0:1] + 1e-6) / math.pi
    qrs_el = torch.atan2(qrs_v[:, 1:2], torch.sqrt(qrs_v[:, 0:1] ** 2 + qrs_v[:, 2:3] ** 2 + 1e-6)) / (0.5 * math.pi)
    st_az = torch.atan2(st_v[:, 2:3], st_v[:, 0:1] + 1e-6) / math.pi
    st_el = torch.atan2(st_v[:, 1:2], torch.sqrt(st_v[:, 0:1] ** 2 + st_v[:, 2:3] ** 2 + 1e-6)) / (0.5 * math.pi)

    cos_qrs_t = ((qrs_v * t_v).sum(dim=-1, keepdim=True) / (qrs_m * t_m + 1e-6)).clamp(-1.0, 1.0)
    cos_st_t = ((st_v * t_v).sum(dim=-1, keepdim=True) / (st_m * t_m + 1e-6)).clamp(-1.0, 1.0)
    cos_qrs_st = ((qrs_v * st_v).sum(dim=-1, keepdim=True) / (qrs_m * st_m + 1e-6)).clamp(-1.0, 1.0)

    r_st_qrs = (st_m / (qrs_m + 0.10)).clamp(0.0, 3.0)
    r_j_qrs = (j_m / (qrs_m + 0.10)).clamp(0.0, 3.0)
    r_t_qrs = (t_m / (qrs_m + 0.10)).clamp(0.0, 3.0)

    def _loop_shape_metrics(
        seg_3t: torch.Tensor,
        mask_1t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if mask_1t is None:
            c_seg = seg_3t - seg_3t.mean(dim=-1, keepdim=True)
            cov = torch.bmm(c_seg, c_seg.transpose(1, 2)) / float(max(seg_3t.shape[-1], 1))
        else:
            denom = mask_1t.sum(dim=-1, keepdim=True).clamp(min=1.0)
            mu = (seg_3t * mask_1t).sum(dim=-1, keepdim=True) / denom
            c_seg = (seg_3t - mu) * mask_1t
            cov = torch.bmm(c_seg, c_seg.transpose(1, 2)) / denom
        eye = torch.eye(3, device=seg_3t.device, dtype=torch.float32).unsqueeze(0)
        eigs = torch.linalg.eigvalsh(cov + 1e-6 * eye).clamp(min=1e-7)  # ascending: (e0, e1, e2)
        planarity = (1.0 - torch.sqrt(eigs[:, 0:1] / eigs[:, 2:3])).clamp(0.0, 1.0)
        elongation = torch.sqrt(eigs[:, 1:2] / eigs[:, 2:3]).clamp(0.0, 1.0)
        return planarity, elongation

    qrs_plan, _ = _loop_shape_metrics(qrs_seg, mask_1t=qrs_mask)
    _, stt_elong = _loop_shape_metrics(stt_seg)

    vcg_feat = torch.cat(
        [
            qrs_v.clamp(-5.0, 5.0),
            qrs_m.clamp(0.0, 6.0),
            qrs_az,
            qrs_el,
            j_v.clamp(-3.0, 3.0),
            j_m.clamp(0.0, 4.0),
            st_v.clamp(-3.0, 3.0),
            st_m.clamp(0.0, 4.0),
            st_az,
            st_el,
            t_v.clamp(-4.0, 4.0),
            t_m.clamp(0.0, 5.0),
            cos_qrs_t,
            cos_st_t,
            cos_qrs_st,
            r_st_qrs,
            r_j_qrs,
            r_t_qrs,
            qrs_plan,
            stt_elong,
        ],
        dim=-1,
    )
    vcg_feat = torch.nan_to_num(vcg_feat, nan=0.0, posinf=0.0, neginf=0.0) * v_vcg
    return vcg_feat


@torch.no_grad()
def extract_beats_and_features_gpu(
    x4: torch.Tensor,
    has_lead4: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `(beats_10=(B,10,200), lead_sqi=(B,4), phys_150=(B,150))` on GPU with 28-D Watch 3D VCG."""
    bsz = x4.shape[0]
    hl4 = (
        torch.ones((bsz,), dtype=torch.float32, device=x4.device)
        if has_lead4 is None
        else has_lead4.float().view(bsz)
    )
    beats_10, lead_sqi, phi_122 = extract_base_beats_and_features_gpu(x4, has_lead4=hl4)
    b8 = beats_10[:, :8, :]
    valid4 = (lead_sqi >= 0.35).float()
    v_limb = valid4[:, 0:1] * valid4[:, 1:2]
    valid8 = torch.cat(
        [valid4[:, 0:1], v_limb, valid4[:, 1:2], v_limb, v_limb, v_limb, v_limb * valid4[:, 2:3], v_limb * valid4[:, 3:4] * hl4.unsqueeze(-1)],
        dim=-1,
    )
    j_idx = _detect_j_idx_from_b8(b8, valid8)
    vcg_28 = compute_watch_3d_vcg_features_gpu(b8, lead_sqi, hl4, j_idx=j_idx)
    phi_150 = torch.cat([phi_122, vcg_28], dim=-1)
    return beats_10, lead_sqi, phi_150

