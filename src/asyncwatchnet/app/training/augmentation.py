"""On-device watch signal augmentation (multi-cutoff causal IIR, LPF bank, dry-electrode wander, rail clipping) and masked 6-head losses."""

from __future__ import annotations

import math
import time
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ...core.signal.beats import extract_base_beats_and_features_gpu
from ...core.signal.dsp import FS, SEG_LEN_4LEAD
from ...core.signal.filters import (
    TRUNK_LPF_CUTOFF_HZ,
    TRUNK_LPF_TAPS,
    WATCH_RAIL_MAX_MV,
    WATCH_RAIL_MIN_MV,
    apply_causal_hpf_on_device,
    apply_linear_phase_fir_gpu,
    build_linear_phase_lpf_kernel,
)


def augment_base_batch_on_device(
    x_bip8_pool: torch.Tensor,
    batch_idx_t: torch.Tensor,
    nst_em: torch.Tensor,
    nst_ma: torch.Tensor,
    nst_bw: torch.Tensor,
    hpf_kernel_bank: Sequence[torch.Tensor],
    target_device: torch.device,
    dev_gen: torch.Generator,
    seg_len: int = SEG_LEN_4LEAD,
    lead4_prob: float = 1.0,
    hpf_prob: float = 0.45,
    rail_clip_prob: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-sample GPU augmentation with multi-cutoff causal IIR watch HPFs (`0.30/0.50/0.67 Hz`) and ADC rail clipping."""
    src_dev = x_bip8_pool.device
    xb8 = x_bip8_pool.index_select(0, batch_idx_t.to(src_dev)).to(device=target_device, dtype=torch.float32)
    bsz, _, t_full = xb8.shape
    gen_dev = dev_gen.device
    b_ar = torch.arange(bsz, device=target_device)

    # 1. Per-sample intercostal placement drift (CR2 ± 1 space, CR4 ± 1 space)
    r3 = torch.rand(bsz, device=gen_dev, generator=dev_gen).to(target_device)
    ch3_idx = torch.where(r3 < 0.60, 3, torch.where(r3 < 0.80, 2, 4))
    r4 = torch.rand(bsz, device=gen_dev, generator=dev_gen).to(target_device)
    ch4_idx = torch.where(r4 < 0.60, 5, torch.where(r4 < 0.80, 4, 6))
    x_sel = torch.stack([xb8[:, 0, :], xb8[:, 1, :], xb8[b_ar, ch3_idx, :], xb8[b_ar, ch4_idx, :]], dim=1)

    max_crop = max(t_full - seg_len, 1)
    crop_starts = torch.randint(0, max_crop, (bsz, 4, 1), device=gen_dev, generator=dev_gen).to(target_device)
    seg_ar = torch.arange(seg_len, device=target_device, dtype=torch.int64).view(1, 1, seg_len)
    crop_idx = (crop_starts + seg_ar).clamp(0, t_full - 1)
    x4 = torch.gather(x_sel, dim=2, index=crop_idx)
    x4 = x4 - x4.mean(dim=-1, keepdim=True)

    # 2. Independent per-sample, per-lead NSTDB ambulatory noise
    max_s = max(int(nst_em.shape[1]) - seg_len - 1, 1)
    s_em = torch.randint(0, max_s, (bsz, 4, 1), device=gen_dev, generator=dev_gen).to(target_device)
    s_ma = torch.randint(0, max_s, (bsz, 4, 1), device=gen_dev, generator=dev_gen).to(target_device)
    s_bw = torch.randint(0, max_s, (bsz, 4, 1), device=gen_dev, generator=dev_gen).to(target_device)
    ch_map = torch.tensor([0, 1, 0, 1], device=target_device, dtype=torch.int64).view(1, 4, 1).expand(bsz, 4, seg_len)
    n_em = nst_em[ch_map, (s_em + seg_ar).clamp(0, nst_em.shape[1] - 1)]
    n_ma = nst_ma[ch_map, (s_ma + seg_ar).clamp(0, nst_ma.shape[1] - 1)]
    n_bw = nst_bw[ch_map, (s_bw + seg_ar).clamp(0, nst_bw.shape[1] - 1)]
    noise_4 = 0.55 * n_em + 0.30 * n_ma + 0.15 * n_bw
    noise_4 = (noise_4 - noise_4.mean(dim=-1, keepdim=True)) / (noise_4.std(dim=-1, keepdim=True) + 1e-6)

    n_mask = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < 0.55).to(device=target_device, dtype=torch.float32)
    snrs = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) * 19.0 - 1.0).to(target_device)
    sig_pow = (x4 * x4).mean(dim=(1, 2), keepdim=True) + 1e-8
    t_std = torch.sqrt(sig_pow / (10.0 ** (snrs / 10.0)))
    x4 = x4 + n_mask * t_std * noise_4

    # 3. Multi-cutoff causal IIR smartwatch high-pass filter bank (`0.30 / 0.50 / 0.67 Hz`)
    if hpf_prob > 0.0 and len(hpf_kernel_bank) > 0:
        hp_apply = (torch.rand((bsz,), device=gen_dev, generator=dev_gen) < hpf_prob).to(target_device)
        k_choice = torch.randint(0, len(hpf_kernel_bank), (bsz,), device=gen_dev, generator=dev_gen).to(target_device)
        x4_out = x4.clone()
        for k_idx, kern in enumerate(hpf_kernel_bank):
            sel_k = hp_apply & (k_choice == k_idx)
            if bool(sel_k.any()):
                x4_out[sel_k] = apply_causal_hpf_on_device(x4[sel_k], kern)
        x4 = x4_out

    # 4. Realistic commercial smartwatch ADC voltage rail saturation (Buelga Suárez 2023)
    if rail_clip_prob > 0.0:
        clip_m = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < rail_clip_prob).to(target_device)
        x4 = torch.where(clip_m, x4.clamp(min=WATCH_RAIL_MIN_MV, max=WATCH_RAIL_MAX_MV), x4)

    # 5. Per-sample 0.5 s electrode contact dropout on 25% of strips
    dlen = min(125, seg_len // 4)
    apply_drop = (torch.rand((bsz,), device=gen_dev, generator=dev_gen) < 0.25).to(target_device)
    dc = torch.randint(0, 4, (bsz,), device=gen_dev, generator=dev_gen).to(target_device)
    ds = torch.randint(40, max(seg_len - dlen - 10, 41), (bsz,), device=gen_dev, generator=dev_gen).to(target_device)
    t_grid = seg_ar.view(1, 1, seg_len)
    c_grid = torch.arange(4, device=target_device).view(1, 4, 1)
    in_hole = (
        apply_drop.view(bsz, 1, 1)
        & (c_grid == dc.view(bsz, 1, 1))
        & (t_grid >= ds.view(bsz, 1, 1))
        & (t_grid < (ds + dlen).view(bsz, 1, 1))
    )
    x4 = torch.where(in_hole, torch.zeros_like(x4), x4)

    # 6. Per-lead gain jitter + dual-mode Lead-4 availability mask
    gains = (0.85 + 0.30 * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
    x4 = x4 * gains
    x4 = x4 - x4.mean(dim=-1, keepdim=True)

    if lead4_prob <= 0.0:
        has_lead4 = torch.zeros((bsz,), dtype=torch.float32, device=target_device)
    elif lead4_prob >= 1.0:
        has_lead4 = torch.ones((bsz,), dtype=torch.float32, device=target_device)
    else:
        has_lead4 = (torch.rand((bsz,), device=gen_dev, generator=dev_gen) < lead4_prob).to(device=target_device, dtype=torch.float32)
    x4[:, 3, :] = x4[:, 3, :] * has_lead4.unsqueeze(-1)
    return x4, has_lead4




@torch.no_grad()
def precompute_best_sqi_starts_pool_gpu(
    x_pool_t: torch.Tensor,
    device: torch.device,
    win_len: int = SEG_LEN_4LEAD,
    stride: int = 250,
    batch_size: int = 2048,
) -> torch.Tensor:
    """Pre-compute per-channel Best-SQI crop start index `(N, 8)` `int16` across the full 10 s training pool on GPU."""
    t0 = time.time()
    n, n_ch, t_full = x_pool_t.shape
    assert n_ch == 8, f"Expected 8-channel pool, got {n_ch}"
    starts = list(range(0, max(t_full - win_len, 0) + 1, stride))
    if not starts or starts[-1] != max(t_full - win_len, 0):
        starts.append(max(t_full - win_len, 0))

    lpf_kern = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS).to(device)
    out_dev = x_pool_t.device
    best_starts_out = torch.zeros((n, 8), dtype=torch.int16, device=out_dev)

    for i in range(0, n, batch_size):
        ed = min(i + batch_size, n)
        xb8 = x_pool_t[i:ed].to(device=device, dtype=torch.float32, non_blocking=True)
        bsz = xb8.shape[0]
        hlb = torch.ones((bsz,), dtype=torch.float32, device=device)
        best_sqi = torch.full((bsz, 8), -1.0, dtype=torch.float32, device=device)
        best_st = torch.zeros((bsz, 8), dtype=torch.int64, device=device)

        for s in starts:
            for ch_off in (0, 4):
                x4 = xb8[:, ch_off : ch_off + 4, s : s + win_len]
                x4 = x4 - x4.mean(dim=-1, keepdim=True)
                x4 = apply_linear_phase_fir_gpu(x4, lpf_kern)
                x4 = x4 - x4.mean(dim=-1, keepdim=True)
                _, lsqi, _ = extract_base_beats_and_features_gpu(x4, has_lead4=hlb)
                better = lsqi > best_sqi[:, ch_off : ch_off + 4]
                best_sqi[:, ch_off : ch_off + 4] = torch.where(better, lsqi, best_sqi[:, ch_off : ch_off + 4])
                best_st[:, ch_off : ch_off + 4] = torch.where(better, int(s), best_st[:, ch_off : ch_off + 4])

        best_starts_out[i:ed] = best_st.to(dtype=torch.int16, device=out_dev, non_blocking=True)

    print(
        f"[data] Pre-computed Best-SQI crop anchors for {n:,} x 8 strips ({best_starts_out.nbytes / 1e6:.1f} MB) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return best_starts_out


@torch.no_grad()
def augment_clinical_batch_on_device(
    x_pool_t: torch.Tensor,
    idx_b: torch.Tensor,
    nst_em: torch.Tensor,
    nst_ma: torch.Tensor,
    nst_bw: torch.Tensor,
    hpf_kernel_bank: Sequence[torch.Tensor],
    lpf_kernel_bank: Sequence[torch.Tensor],
    target_device: torch.device,
    dev_gen: torch.Generator,
    seg_len: int = SEG_LEN_4LEAD,
    lead4_prob: float = 0.70,
    hpf_prob: float = 0.50,
    lpf_prob: float = 0.35,
    mains_prob: float = 0.25,
    wander_prob: float = 0.35,
    quant_prob: float = 0.25,
    rail_clip_prob: float = 0.30,
    best_starts_t: Optional[torch.Tensor] = None,
    best_sqi_prob: float = 0.70,
    best_sqi_jitter: int = 48,
    lead_gain_lo: float = 0.88,
    lead_gain_hi: float = 1.12,
    dry_wander_prob: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GPU batch synthesizer with full multi-vendor hospital & smartwatch acquisition domain randomization."""
    gen_dev = dev_gen.device
    xb8 = x_pool_t.index_select(0, idx_b).to(device=target_device, dtype=torch.float32, non_blocking=True)
    bsz, _, t_full = xb8.shape
    b_ar = torch.arange(bsz, device=target_device)

    # 1. Anatomical chest-drift lead selection & independent asynchronous crops (Best-SQI-anchored)
    r3 = torch.rand(bsz, device=gen_dev, generator=dev_gen).to(target_device)
    ch3_idx = torch.where(r3 < 0.72, 3, torch.where(r3 < 0.86, 2, 4))
    r4 = torch.rand(bsz, device=gen_dev, generator=dev_gen).to(target_device)
    ch4_idx = torch.where(r4 < 0.60, 5, torch.where(r4 < 0.80, 4, 6))
    x_sel = torch.stack([xb8[:, 0, :], xb8[:, 1, :], xb8[b_ar, ch3_idx, :], xb8[b_ar, ch4_idx, :]], dim=1)

    max_crop = max(t_full - seg_len, 1)
    crop_starts = torch.randint(0, max_crop, (bsz, 4, 1), device=gen_dev, generator=dev_gen).to(target_device)
    if best_starts_t is not None and best_sqi_prob > 0.0:
        bs8 = best_starts_t.index_select(0, idx_b).to(device=target_device, dtype=torch.int64, non_blocking=True)
        bs4 = torch.stack([bs8[:, 0], bs8[:, 1], bs8[b_ar, ch3_idx], bs8[b_ar, ch4_idx]], dim=1).unsqueeze(-1)
        if seg_len != SEG_LEN_4LEAD:
            bs4 = bs4 - ((seg_len - SEG_LEN_4LEAD) // 2)
        if best_sqi_jitter > 0:
            jit = torch.randint(-best_sqi_jitter, best_sqi_jitter + 1, (bsz, 4, 1), device=gen_dev, generator=dev_gen).to(target_device)
            bs4 = bs4 + jit
        bs4 = bs4.clamp(0, max_crop)
        use_bs = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < best_sqi_prob).to(target_device)
        crop_starts = torch.where(use_bs, bs4, crop_starts)
    seg_ar = torch.arange(seg_len, device=target_device, dtype=torch.int64).view(1, 1, seg_len)
    crop_idx = (crop_starts + seg_ar).clamp(0, t_full - 1)
    x4 = torch.gather(x_sel, dim=2, index=crop_idx)
    x4 = x4 - x4.mean(dim=-1, keepdim=True)

    # 2. Wide global body-habitus amplitude scaling (`0.65x..1.45x`) + per-lead contact/posture gain jitter
    apply_glob = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < 0.85).to(target_device)
    glob_gain = (0.65 + 0.80 * torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen)).to(target_device)
    lead_span = max(float(lead_gain_hi) - float(lead_gain_lo), 0.0)
    lead_gain = (float(lead_gain_lo) + lead_span * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
    x4 = x4 * torch.where(apply_glob, glob_gain, torch.ones_like(glob_gain)) * lead_gain

    # 3. Independent per-sample, per-lead NSTDB ambulatory noise (55% of strips)
    max_s = max(int(nst_em.shape[1]) - seg_len - 1, 1)
    s_em = torch.randint(0, max_s, (bsz, 4, 1), device=gen_dev, generator=dev_gen).to(target_device)
    s_ma = torch.randint(0, max_s, (bsz, 4, 1), device=gen_dev, generator=dev_gen).to(target_device)
    s_bw = torch.randint(0, max_s, (bsz, 4, 1), device=gen_dev, generator=dev_gen).to(target_device)
    ch_map = torch.tensor([0, 1, 0, 1], device=target_device, dtype=torch.int64).view(1, 4, 1).expand(bsz, 4, seg_len)
    n_em = nst_em[ch_map, (s_em + seg_ar).clamp(0, nst_em.shape[1] - 1)]
    n_ma = nst_ma[ch_map, (s_ma + seg_ar).clamp(0, nst_ma.shape[1] - 1)]
    n_bw = nst_bw[ch_map, (s_bw + seg_ar).clamp(0, nst_bw.shape[1] - 1)]
    noise_4 = 0.55 * n_em + 0.30 * n_ma + 0.15 * n_bw
    noise_4 = (noise_4 - noise_4.mean(dim=-1, keepdim=True)) / (noise_4.std(dim=-1, keepdim=True) + 1e-6)

    n_mask = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < 0.55).to(device=target_device, dtype=torch.float32)
    snrs = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) * 19.0 - 1.0).to(target_device)
    sig_pow = (x4 * x4).mean(dim=(1, 2), keepdim=True) + 1e-8
    t_std = torch.sqrt(sig_pow / (10.0 ** (snrs / 10.0)))
    x4 = x4 + n_mask * t_std * noise_4

    # 4. Synthetic respiratory baseline wander (0.15-0.35 Hz) + 50/60 Hz mains hum
    t_sec = torch.arange(seg_len, device=target_device, dtype=torch.float32).view(1, 1, seg_len) / float(FS)
    if wander_prob > 0.0:
        w_m = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < wander_prob).to(device=target_device, dtype=torch.float32)
        w_f = (0.15 + 0.20 * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        w_p = (2.0 * math.pi * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        w_a = (0.04 + 0.14 * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        x4 = x4 + w_m * w_a * torch.sin(2.0 * math.pi * w_f * t_sec + w_p)

    if mains_prob > 0.0:
        m_m = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < mains_prob).to(device=target_device, dtype=torch.float32)
        is_60 = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < 0.5).to(target_device)
        m_f = torch.where(is_60, torch.full((bsz, 1, 1), 60.0, device=target_device), torch.full((bsz, 1, 1), 50.0, device=target_device))
        m_p = (2.0 * math.pi * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        m_a = (0.008 + 0.032 * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        x4 = x4 + m_m * m_a * (torch.sin(2.0 * math.pi * m_f * t_sec + m_p) + 0.25 * torch.sin(4.0 * math.pi * m_f * t_sec + 2.0 * m_p))

    # 5. Multi-cutoff causal IIR smartwatch HPF (`0.30 / 0.50 / 0.67 / 0.80 Hz`)
    if hpf_prob > 0.0 and len(hpf_kernel_bank) > 0:
        hp_apply = (torch.rand((bsz,), device=gen_dev, generator=dev_gen) < hpf_prob).to(target_device)
        k_choice = torch.randint(0, len(hpf_kernel_bank), (bsz,), device=gen_dev, generator=dev_gen).to(target_device)
        x4_out = x4.clone()
        for k_idx, kern in enumerate(hpf_kernel_bank):
            sel_k = hp_apply & (k_choice == k_idx)
            if bool(sel_k.any()):
                x4_out[sel_k] = apply_causal_hpf_on_device(x4[sel_k], kern)
        x4 = x4_out

    # 5b. Post-HPF Real-Watch Dry-Electrode Contact Wander (0.15-1.45 Hz)
    # Real Apple Watch S7 & Samsung Galaxy W4 carry ~8.6% <0.5 Hz and 2.1x 0.75-1.5 Hz surviving contact drift.
    # Applying this AFTER Step 5 guarantees Slab A experiences realistic dry-electrode drift without ST60 phase bias.
    if dry_wander_prob > 0.0:
        dw_strip = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < dry_wander_prob).to(target_device)
        # 75% all-watch (all 4 leads), 25% mixed/single-lead watch swap (subset of leads)
        is_mixed = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < 0.25).to(target_device)
        lead_sel = (torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen) < 0.50).to(target_device)
        lead_sel[:, 0:1, :] = True  # ensure at least Lead I participates when mixed
        dw_mask = (dw_strip & torch.where(is_mixed, lead_sel, torch.ones_like(lead_sel))).to(dtype=torch.float32)

        lead_rms = torch.sqrt((x4 * x4).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=0.04, max=1.50)
        # Band 1 (0.15-0.65 Hz primary dry-contact drift): 4%-14% of signal power (centered near 8.6%!)
        f1 = (0.15 + 0.50 * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        p1 = (2.0 * math.pi * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        pwr1 = (0.04 + 0.10 * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        # Band 2 (0.65-1.45 Hz finger-pressure / respiratory contact modulation): 2%-8% of signal power
        f2 = (0.65 + 0.80 * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        p2 = (2.0 * math.pi * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        pwr2 = (0.02 + 0.06 * torch.rand((bsz, 4, 1), device=gen_dev, generator=dev_gen)).to(target_device)

        # sinusoid RMS is amp / sqrt(2) -> amp = sqrt(2 * pwr) * lead_rms
        w_dry = (
            torch.sqrt(2.0 * pwr1) * lead_rms * torch.sin(2.0 * math.pi * f1 * t_sec + p1)
            + torch.sqrt(2.0 * pwr2) * lead_rms * torch.sin(2.0 * math.pi * f2 * t_sec + p2)
        )
        x4 = x4 + dw_mask * w_dry

    # 6. Random smooth-watch / hospital-cart LPF jitter (`25 / 30 / 35 Hz`)
    if lpf_prob > 0.0 and len(lpf_kernel_bank) > 0:
        lp_apply = (torch.rand((bsz,), device=gen_dev, generator=dev_gen) < lpf_prob).to(target_device)
        lk_choice = torch.randint(0, len(lpf_kernel_bank), (bsz,), device=gen_dev, generator=dev_gen).to(target_device)
        x4_lp = x4.clone()
        for k_idx, lkern in enumerate(lpf_kernel_bank):
            sel_l = lp_apply & (lk_choice == k_idx)
            if bool(sel_l.any()):
                x4_lp[sel_l] = apply_linear_phase_fir_gpu(x4[sel_l], lkern)
        x4 = x4_lp

    # 7. ADC quantization jitter (`2-10 uV` steps) + watch voltage rail saturation
    if quant_prob > 0.0:
        q_m = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < quant_prob).to(target_device)
        q_step = (0.002 + 0.008 * torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        x4 = torch.where(q_m, torch.round(x4 / q_step) * q_step, x4)

    if rail_clip_prob > 0.0:
        clip_m = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < rail_clip_prob).to(target_device)
        x4 = torch.where(clip_m, x4.clamp(min=WATCH_RAIL_MIN_MV, max=WATCH_RAIL_MAX_MV), x4)

    # 8. Per-sample 0.5 s electrode contact dropout (25%; restrict to active channels on ALL_3L batches)
    dlen = min(125, seg_len // 4)
    apply_drop = (torch.rand((bsz,), device=gen_dev, generator=dev_gen) < 0.25).to(target_device)
    n_active_drop_ch = 3 if lead4_prob <= 0.0 else 4
    dc = torch.randint(0, n_active_drop_ch, (bsz,), device=gen_dev, generator=dev_gen).to(target_device)
    ds = torch.randint(40, max(seg_len - dlen - 10, 41), (bsz,), device=gen_dev, generator=dev_gen).to(target_device)
    t_grid = seg_ar.view(1, 1, seg_len)
    c_grid = torch.arange(4, device=target_device).view(1, 4, 1)
    in_hole = (
        apply_drop.view(bsz, 1, 1)
        & (c_grid == dc.view(bsz, 1, 1))
        & (t_grid >= ds.view(bsz, 1, 1))
        & (t_grid < (ds + dlen).view(bsz, 1, 1))
    )
    x4 = torch.where(in_hole, torch.zeros_like(x4), x4)
    x4 = x4 - x4.mean(dim=-1, keepdim=True)

    if lead4_prob <= 0.0:
        has_lead4 = torch.zeros((bsz,), dtype=torch.float32, device=target_device)
    elif lead4_prob >= 1.0:
        has_lead4 = torch.ones((bsz,), dtype=torch.float32, device=target_device)
    else:
        has_lead4 = (torch.rand((bsz,), device=gen_dev, generator=dev_gen) < lead4_prob).to(device=target_device, dtype=torch.float32)
    x4[:, 3, :] = x4[:, 3, :] * has_lead4.unsqueeze(-1)
    return x4, has_lead4


def masked_domain_weighted_clinical_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    sample_weights: torch.Tensor,
    pos_weights: torch.Tensor,
    head_weights: torch.Tensor,
    ber_hard_neg_weight: float = 4.5,
    peric_hard_neg_weight: float = 3.0,
    old_scar_hard_neg_weight: float = 2.0,
    conduction_hard_neg_weight: float = 1.75,
    conduction_pos_boost: float = 2.2,
    ste_ber_contrast_weight: float = 0.22,
    ste_scar_contrast_weight: float = 0.12,
    logit_l2_weight: float = 1.5e-4,
) -> torch.Tensor:
    """V4 6-head BCE + BER/Peric/Scar hard-neg + `STE+Conduction` positive boost + mild logit confidence regularization."""
    lf = logits.float()
    raw = F.binary_cross_entropy_with_logits(lf, targets, pos_weight=pos_weights, reduction="none")
    eff_w = (masks * sample_weights.unsqueeze(-1)).clone()

    confirmed_ber = ((targets[:, 4] == 1.0) & (masks[:, 4] > 0.0) & (targets[:, 0] == 0.0)).float()
    confirmed_peric = ((targets[:, 5] == 1.0) & (masks[:, 5] > 0.0) & (targets[:, 0] == 0.0)).float()
    isolated_scar = ((targets[:, 2] == 1.0) & (targets[:, 0] == 0.0) & (targets[:, 1] == 0.0)).float()
    non_acute_lvh = (
        ((targets[:, 6] == 1.0) & (targets[:, 0] == 0.0) & (targets[:, 1] == 0.0))
        if targets.shape[1] >= 7
        else torch.zeros_like(targets[:, 3], dtype=torch.bool)
    )
    non_acute_cond = (
        (((targets[:, 3] == 1.0) & (targets[:, 0] == 0.0) & (targets[:, 1] == 0.0)) | non_acute_lvh).float()
    )
    ste_with_cond = ((targets[:, 0] == 1.0) & (targets[:, 3] == 1.0)).float()

    boost_h0 = (
        1.0
        + max(ber_hard_neg_weight - 1.0, 0.0) * confirmed_ber
        + max(peric_hard_neg_weight - 1.0, 0.0) * confirmed_peric
        + max(old_scar_hard_neg_weight - 1.0, 0.0) * isolated_scar
        + max(conduction_hard_neg_weight - 1.0, 0.0) * non_acute_cond
        + max(conduction_pos_boost - 1.0, 0.0) * ste_with_cond
    )
    boost_h1 = 1.0 + max(ber_hard_neg_weight - 1.0, 0.0) * confirmed_ber

    eff_w[:, 0] = eff_w[:, 0] * boost_h0
    eff_w[:, 1] = eff_w[:, 1] * boost_h1

    per_head = (raw * eff_w).sum(dim=0) / eff_w.sum(dim=0).clamp(min=1.0)
    total_loss = (per_head * head_weights).sum()
    batch_w_floor = (0.15 * sample_weights.sum()).clamp(min=1.0)

    if ste_ber_contrast_weight > 0.0:
        both_m = (masks[:, 0] > 0.0) & (masks[:, 4] > 0.0)
        is_focal_ste = both_m & (targets[:, 0] == 1.0) & (targets[:, 4] == 0.0)
        is_benign_ber = both_m & (targets[:, 4] == 1.0) & (targets[:, 0] == 0.0)
        c_focal = F.softplus(lf[:, 4] - lf[:, 0] + 1.0) * is_focal_ste.float() * sample_weights
        c_ber = F.softplus(lf[:, 0] - lf[:, 4] + 1.0) * is_benign_ber.float() * sample_weights
        denom = torch.maximum(((is_focal_ste.float() + is_benign_ber.float()) * sample_weights).sum(), batch_w_floor)
        total_loss = total_loss + ste_ber_contrast_weight * (c_focal.sum() + c_ber.sum()) / denom

    if ste_scar_contrast_weight > 0.0:
        both_s = (masks[:, 0] > 0.0) & (masks[:, 2] > 0.0)
        is_ste_only = both_s & (targets[:, 0] == 1.0)
        is_old_only = both_s & (targets[:, 2] == 1.0) & (targets[:, 0] == 0.0) & (targets[:, 1] == 0.0)
        c_ac = F.softplus(lf[:, 2] - lf[:, 0] + 0.75) * is_ste_only.float() * sample_weights
        c_sc = F.softplus(lf[:, 0] - lf[:, 2] + 0.75) * is_old_only.float() * sample_weights
        denom_s = torch.maximum(((is_ste_only.float() + is_old_only.float()) * sample_weights).sum(), batch_w_floor)
        total_loss = total_loss + ste_scar_contrast_weight * (c_ac.sum() + c_sc.sum()) / denom_s

    # Mild logit L2 confidence regularization prevents extreme -6.0 in-distribution normal logits vs unseen hospitals
    if logit_l2_weight > 0.0:
        total_loss = total_loss + float(logit_l2_weight) * (lf * lf).mean()

    return total_loss


@torch.no_grad()
def _augment_klead_batch_on_device(
    raw8_b: torch.Tensor,
    ch_idx: Tuple[int, ...],
    nst_em: torch.Tensor,
    nst_ma: torch.Tensor,
    nst_bw: torch.Tensor,
    hpf_bank: Sequence[torch.Tensor],
    target_device: torch.device,
    dev_gen: torch.Generator,
    seg_len: int = SEG_LEN_4LEAD,
    hpf_prob: float = 0.60,
    dry_wander_prob: float = 0.70,
) -> torch.Tensor:
    """Uniform sequential `K`-lead (`K in 1..8`) GPU crop + smartwatch HPF + dry-wander + NSTDB augmenter."""
    gen_dev = dev_gen.device
    bsz, _, t_full = raw8_b.shape
    k = len(ch_idx)
    x_sel = raw8_b[:, list(ch_idx), :]
    max_crop = max(t_full - seg_len, 1)
    crop_starts = torch.randint(0, max_crop, (bsz, k, 1), device=gen_dev, generator=dev_gen).to(target_device)
    seg_ar = torch.arange(seg_len, device=target_device, dtype=torch.int64).view(1, 1, seg_len)
    xk = torch.gather(x_sel, dim=2, index=(crop_starts + seg_ar).clamp(0, t_full - 1))
    xk = xk - xk.mean(dim=-1, keepdim=True)

    glob_gain = (0.65 + 0.80 * torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen)).to(target_device)
    lead_gain = (0.72 + 0.70 * torch.rand((bsz, k, 1), device=gen_dev, generator=dev_gen)).to(target_device)
    xk = xk * glob_gain * lead_gain

    max_s = max(int(nst_em.shape[1]) - seg_len - 1, 1)
    s_em = torch.randint(0, max_s, (bsz, k, 1), device=gen_dev, generator=dev_gen).to(target_device)
    s_ma = torch.randint(0, max_s, (bsz, k, 1), device=gen_dev, generator=dev_gen).to(target_device)
    s_bw = torch.randint(0, max_s, (bsz, k, 1), device=gen_dev, generator=dev_gen).to(target_device)
    ch_map = (torch.arange(k, device=target_device, dtype=torch.int64) % 2).view(1, k, 1).expand(bsz, k, seg_len)
    noise_k = (
        0.55 * nst_em[ch_map, (s_em + seg_ar).clamp(0, nst_em.shape[1] - 1)]
        + 0.30 * nst_ma[ch_map, (s_ma + seg_ar).clamp(0, nst_ma.shape[1] - 1)]
        + 0.15 * nst_bw[ch_map, (s_bw + seg_ar).clamp(0, nst_bw.shape[1] - 1)]
    )
    noise_k = (noise_k - noise_k.mean(dim=-1, keepdim=True)) / (noise_k.std(dim=-1, keepdim=True) + 1e-6)
    n_mask = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < 0.55).to(device=target_device, dtype=torch.float32)
    snrs = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) * 19.0 - 1.0).to(target_device)
    sig_pow = (xk * xk).mean(dim=(1, 2), keepdim=True) + 1e-8
    xk = xk + n_mask * torch.sqrt(sig_pow / (10.0 ** (snrs / 10.0))) * noise_k

    if hpf_prob > 0.0 and len(hpf_bank) > 0:
        hp_apply = (torch.rand((bsz,), device=gen_dev, generator=dev_gen) < hpf_prob).to(target_device)
        k_choice = torch.randint(0, len(hpf_bank), (bsz,), device=gen_dev, generator=dev_gen).to(target_device)
        xk_out = xk.clone()
        for ki, kern in enumerate(hpf_bank):
            sel_k = hp_apply & (k_choice == ki)
            if bool(sel_k.any()):
                xk_out[sel_k] = apply_causal_hpf_on_device(xk[sel_k], kern)
        xk = xk_out

    if dry_wander_prob > 0.0:
        t_sec = torch.arange(seg_len, device=target_device, dtype=torch.float32).view(1, 1, seg_len) / float(FS)
        dw_m = (torch.rand((bsz, 1, 1), device=gen_dev, generator=dev_gen) < dry_wander_prob).to(device=target_device, dtype=torch.float32)
        rms_k = torch.sqrt((xk * xk).mean(dim=-1, keepdim=True) + 1e-6).clamp(min=0.04, max=1.50)
        f1 = (0.15 + 0.50 * torch.rand((bsz, k, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        p1 = (2.0 * math.pi * torch.rand((bsz, k, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        pwr1 = (0.04 + 0.10 * torch.rand((bsz, k, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        f2 = (0.65 + 0.80 * torch.rand((bsz, k, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        p2 = (2.0 * math.pi * torch.rand((bsz, k, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        pwr2 = (0.02 + 0.06 * torch.rand((bsz, k, 1), device=gen_dev, generator=dev_gen)).to(target_device)
        w_dry = (
            torch.sqrt(2.0 * pwr1) * rms_k * torch.sin(2.0 * math.pi * f1 * t_sec + p1)
            + torch.sqrt(2.0 * pwr2) * rms_k * torch.sin(2.0 * math.pi * f2 * t_sec + p2)
        )
        xk = xk + dw_m * w_dry

    return xk - xk.mean(dim=-1, keepdim=True)

