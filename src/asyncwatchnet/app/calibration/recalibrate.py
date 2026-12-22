"""Conformal and Best-SQI threshold recalibration on held-out calibration splits."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from ...adapters.cli.base import Command, CommandStage, CommandTier, add_checkpoint_arg, add_runtime_args
from ...adapters.cohorts import assert_strict_patient_disjointness, assign_patient_3way_subsplit
from ...adapters.cohorts.mimic.ingest import load_mimic_fold, load_mimic_fold_lat3
from ...adapters.cohorts.mimic.parser import build_mimic_6head_labels_deterministic
from ...adapters.cohorts.nstdb import ensure_nstdb_250hz
from ...adapters.cohorts.ptbxl import (
    build_ptbxl_6head_labels_clean,
    ensure_ptbxl_f9_f10_250hz,
    ensure_ptbxl_f9_f10_lat3_250hz,
    ensure_ptbxl_metadata,
)
from ...core.models.clinical import (
    infer_ensemble_logits_and_sqi,
    load_clinical_checkpoint,
)
from ...core.signal.dsp import (
    derive_bipolar_8lead_chest,
    mix_nstdb_noise,
    slice_sequential_4lead_windows,
    slice_sequential_windows,
)
from ...core.triage.conformal import (
    DEFAULT_ALPHA_HEAD,
    DEFAULT_ALPHA_UNION_ISCH_3L,
    DEFAULT_ALPHA_UNION_ISCH_4L,
    DEFAULT_ALPHA_UNION_STE_3L,
    DEFAULT_ALPHA_UNION_STE_4L,
    DEFAULT_ALPHA_VETO,
    DEFAULT_SQI_FALLBACK_THR,
    DEFAULT_SQI_MEAN_THR_3L,
    DEFAULT_SQI_MEAN_THR_4L,
    _calibrate_single_arm_from_arrays,
    calc_auroc,
)
from ...core.triage.routing import (
    fit_routing_policy_on_dev_select,
    route_3l_to_4l_regime_a,
)
from ...core.triage.safety import (
    apply_clinical_triage,
    apply_logit_combiner,
    compute_stage2_differential_probs,
    fit_multihead_logit_combiner_on_dev_select,
    fit_stage2_ber_veto_on_dev_select,
)
from .capture import BestSQIFallbackConfig, infer_best_sqi_fb_5s


def recalibrate_best_sqi(
    checkpoint_path: str,
    cache_dir: str,
    out_weights_dir: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    sqi_fallback_thr: float = DEFAULT_SQI_FALLBACK_THR,
    sqi_fallback_mean_thr_4l: float = DEFAULT_SQI_MEAN_THR_4L,
    sqi_fallback_mean_thr_3l: float = DEFAULT_SQI_MEAN_THR_3L,
    alpha_union_ste_3l: float = DEFAULT_ALPHA_UNION_STE_3L,
    alpha_union_isch_3l: float = DEFAULT_ALPHA_UNION_ISCH_3L,
    alpha_union_ste_4l: float = DEFAULT_ALPHA_UNION_STE_4L,
    alpha_union_isch_4l: float = DEFAULT_ALPHA_UNION_ISCH_4L,
    batch_size: int = 512,
    out_ckpt_name: str = "asyncwatchnet_bestsqi_clinical.pt",
    on_checkpoint_saved: Optional[Any] = None,
) -> Dict[str, Any]:
    """Zero-retraining conformal recalibration of frozen `AsyncWatchNet-v4` for `best_sqi_2.5s_fb_5s` capture.

    Preserves all neural weights (`state_dicts`) bit-for-bit, fits combiners + Stage-2 conditional BER veto +
    Regime-A routing strictly on `DEV-SELECT` (PTB-XL F9 + MIMIC F8), calibrates `3L`, `Always-4L`, and
    post-selection-valid `Routed-4L` strictly on `CONFORMAL-CAL` under `best_sqi_2.5s_fb_5s`, and audits
    Before (`fixed_2.5s`) -> After (`best_sqi_2.5s_fb_5s`) on untouched `DEV-EVAL` (Test Vault SEALED!).
    """
    import hashlib


    t0 = time.time()
    os.makedirs(out_weights_dir, exist_ok=True)
    os.makedirs(out_artifacts_dir, exist_ok=True)
    mimic_dir = packed_mimic_dir or os.path.join(cache_dir, "mimic_iv_ecg_250hz_5lead")

    models, old_c4_always, _old_c4_routed, _old_c3, _old_routing, ckpt_raw, old_sha = load_clinical_checkpoint(
        checkpoint_path, device=device
    )
    n_h = int(getattr(models[0], "n_heads", 6)) if models else 6
    split_conf = n_h >= 7
    old_comb4 = ckpt_raw.get("logit_combiner_4lead") or old_c4_always.get("logit_combiner")
    old_s2_4 = ckpt_raw.get("stage2_diff_4lead") or old_c4_always.get("stage2_diff")
    nstdb = ensure_nstdb_250hz(cache_dir)

    # 1. Load ONLY PTB-XL Fold 9 & MIMIC Fold 8 metadata (Test Vault F10 & F9 STRICTLY SEALED!)
    df_ptb = ensure_ptbxl_metadata(cache_dir)
    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df_ptb)
    ptb_f910_lat3 = ensure_ptbxl_f9_f10_lat3_250hz(cache_dir, df_ptb)
    df_ptb_f910 = df_ptb[df_ptb["strat_fold"].isin([9, 10])].copy()
    idx_f9 = np.where(ptb_f910["fold"] == 9)[0]
    df_ptb_f9 = df_ptb_f910.iloc[idx_f9].copy().reset_index(drop=True)
    x8_ptb_f9 = np.concatenate(
        [ptb_f910["X5"][idx_f9].astype(np.float32), ptb_f910_lat3[idx_f9].astype(np.float32)], axis=1
    )
    bip8_ptb_f9 = derive_bipolar_8lead_chest(x8_ptb_f9)
    Y_ptb_f9, M_ptb_f9 = build_ptbxl_6head_labels_clean(df_ptb_f9, split_confounder_head=split_conf)
    ptb_f9_sub = np.array([assign_patient_3way_subsplit(int(pid), "ptbxl") for pid in df_ptb_f9["patient_id"].values])

    x5_f8, meta_f8 = load_mimic_fold(mimic_dir, fold=8, mmap_mode="r")
    xl_f8 = load_mimic_fold_lat3(mimic_dir, fold=8, mmap_mode="r")
    valid_f8 = np.flatnonzero(meta_f8["decode_ok"].astype(bool).values & meta_f8["is_full_10s"].astype(bool).values)
    meta_f8_valid = meta_f8.iloc[valid_f8].reset_index(drop=True)
    unique_f8_sids = meta_f8_valid["subject_id"].astype(int).unique()
    sid_to_sub = {int(s): assign_patient_3way_subsplit(int(s), "mimic_f8") for s in unique_f8_sids}
    f8_sub_col = meta_f8_valid["subject_id"].astype(int).map(sid_to_sub).values

    assert_strict_patient_disjointness(
        {
            "f8_dev_select": set(meta_f8_valid.loc[f8_sub_col == "dev_select", "subject_id"].astype(int).unique()),
            "f8_conformal_cal": set(meta_f8_valid.loc[f8_sub_col == "conformal_cal", "subject_id"].astype(int).unique()),
            "f8_dev_eval": set(meta_f8_valid.loc[f8_sub_col == "dev_eval", "subject_id"].astype(int).unique()),
        },
        dataset_name="MIMIC-IV-ECG Fold 8 (Best-SQI Recalibration; Fold 9 Sealed)",
    )

    def _split_indices(sp_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
        ptb_m = ptb_f9_sub == sp_name
        sp_loc = np.flatnonzero(f8_sub_col == sp_name)
        raw_rows = valid_f8[sp_loc]
        sp_meta = meta_f8_valid.iloc[sp_loc].reset_index(drop=True)
        Y_f8, M_f8, aux_f8 = build_mimic_6head_labels_deterministic(sp_meta, split_confounder_head=split_conf)
        keep_u = aux_f8["usable_mask"]
        raw_rows = raw_rows[keep_u]
        sp_meta = sp_meta.iloc[np.flatnonzero(keep_u)].reset_index(drop=True)
        Y_f8, M_f8 = Y_f8[keep_u], M_f8[keep_u]
        Y_all = np.concatenate([Y_ptb_f9[ptb_m], Y_f8], axis=0)
        M_all = np.concatenate([M_ptb_f9[ptb_m], M_f8], axis=0)
        return ptb_m, raw_rows, Y_all, M_all, sp_meta

    def _stream_infer_split(
        ptb_m: np.ndarray,
        raw_rows: np.ndarray,
        mode: str,
        snr_db: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        n_ptb = int(ptb_m.sum())
        n_f8 = len(raw_rows)
        n_tot = n_ptb + n_f8
        n_h = int(getattr(models[0], "n_heads", 6)) if models else 6
        lg3_all = np.empty((n_tot, n_h), dtype=np.float32)
        sq3_all = np.empty((n_tot, 4), dtype=np.float32)
        lg4_all = np.empty((n_tot, n_h), dtype=np.float32)
        sq4_all = np.empty((n_tot, 4), dtype=np.float32)
        u4_count = 0

        def _proc_chunk(bip8_c: np.ndarray, out_st: int, out_ed: int) -> int:
            x3_10 = bip8_c[:, [0, 1, 3], :]
            x4_10 = bip8_c[:, [0, 1, 3, 5], :]
            if snr_db is not None and rng is not None:
                x3_10 = mix_nstdb_noise(x3_10, snr_db, rng, nstdb)
                x4_10 = mix_nstdb_noise(x4_10, snr_db, rng, nstdb)
            if mode == "best_sqi_2.5s_fb_5s":
                recal_cfg = BestSQIFallbackConfig(
                    sqi_min_thr=float(sqi_fallback_thr),
                    sqi_mean_thr_4l=float(sqi_fallback_mean_thr_4l),
                    sqi_mean_thr_3l=float(sqi_fallback_mean_thr_3l),
                )
                l3, s3, _ = infer_best_sqi_fb_5s(models, x3_10, device=device, config=recal_cfg, batch_size=batch_size)
                l4, s4, u4 = infer_best_sqi_fb_5s(models, x4_10, device=device, config=recal_cfg, batch_size=batch_size)
                fb_n = int(u4.sum())
            else:
                l3, s3 = infer_ensemble_logits_and_sqi(models, slice_sequential_windows(x3_10), device=device, batch_size=batch_size)
                l4, s4 = infer_ensemble_logits_and_sqi(models, slice_sequential_4lead_windows(x4_10), device=device, batch_size=batch_size)
                fb_n = 0
            lg3_all[out_st:out_ed], sq3_all[out_st:out_ed] = l3, s3
            lg4_all[out_st:out_ed], sq4_all[out_st:out_ed] = l4, s4
            return fb_n

        u4_count += _proc_chunk(bip8_ptb_f9[ptb_m], 0, n_ptb)
        for st_i in range(0, n_f8, 4096):
            ed_i = min(st_i + 4096, n_f8)
            r_sl = raw_rows[st_i:ed_i]
            x8_b = np.concatenate([np.asarray(x5_f8[r_sl], dtype=np.float32), np.asarray(xl_f8[r_sl], dtype=np.float32)], axis=1)
            u4_count += _proc_chunk(derive_bipolar_8lead_chest(x8_b), n_ptb + st_i, n_ptb + ed_i)
        return lg3_all, sq3_all, lg4_all, sq4_all, (100.0 * u4_count / max(n_tot, 1))

    # 2. Fit Stage-1 Combiners + Stage-2 Conditional BER Veto + Regime-A Routing on `DEV-SELECT`
    ptb_sel_m, f8_sel_rows, Y_sel, M_sel, _ = _split_indices("dev_select")
    print(f"[recal-v4] Extracting Best-SQI (`2.5s -> 5.0s`, thr={sqi_fallback_thr}) logits on DEV-SELECT (n={len(Y_sel):,})...", flush=True)
    lg_sel_3l, _, lg_sel_4l, _, sel_fb_pct = _stream_infer_split(ptb_sel_m, f8_sel_rows, mode="best_sqi_2.5s_fb_5s")
    print(f"  [recal-v4] DEV-SELECT 4L 5.0s fallback rate: {sel_fb_pct:.2f}%", flush=True)

    combiner_4l = fit_multihead_logit_combiner_on_dev_select(lg_sel_4l, Y_sel, M_sel)
    combiner_3l = fit_multihead_logit_combiner_on_dev_select(lg_sel_3l, Y_sel, M_sel)
    stage2_diff_4l = fit_stage2_ber_veto_on_dev_select(lg_sel_4l, Y_sel, M_sel)
    stage2_diff_3l = fit_stage2_ber_veto_on_dev_select(lg_sel_3l, Y_sel, M_sel)
    p_sel_3l_comb = apply_logit_combiner(lg_sel_3l, combiner_3l)
    routing_policy_a = fit_routing_policy_on_dev_select(p_sel_3l_comb, Y_sel, M_sel)

    # 3. Calibrate Finite-Sample Split-Conformal Quantiles (`3L`, `Always-4L`, `Routed-4L`) strictly on `CONFORMAL-CAL`
    ptb_cal_m, f8_cal_rows, Y_cal, M_cal, _ = _split_indices("conformal_cal")
    print(f"[recal-v4] Calibrating Best-SQI Conformal Quantiles on CONFORMAL-CAL (n={len(Y_cal):,}, SNRs=clean/12/6/0 dB)...", flush=True)
    rng_cal = np.random.default_rng(202641)
    p3_list, sq3_list, p4_list, sq4_list, esc_masks = [], [], [], [], []
    pd3_list = [] if (stage2_diff_3l and stage2_diff_3l.get("enabled")) else None
    pd4_list = [] if (stage2_diff_4l and stage2_diff_4l.get("enabled")) else None

    for snr in (None, 12.0, 6.0, 0.0):
        lg3_c, sq3_c, lg4_c, sq4_c, fb_c = _stream_infer_split(
            ptb_cal_m, f8_cal_rows, mode="best_sqi_2.5s_fb_5s", snr_db=snr, rng=rng_cal
        )
        print(f"  [recal-v4] CONFORMAL-CAL snr={snr}: 4L 5.0s fallback={fb_c:.2f}%", flush=True)
        p3 = apply_logit_combiner(lg3_c, combiner_3l)
        p4 = apply_logit_combiner(lg4_c, combiner_4l)
        esc_m = route_3l_to_4l_regime_a(p3, sq3_c[:, :3], routing_policy_a)
        p3_list.append(p3)
        sq3_list.append(sq3_c[:, :3])
        p4_list.append(p4)
        sq4_list.append(sq4_c)
        esc_masks.append(esc_m)
        if pd3_list is not None:
            pd3_list.append(compute_stage2_differential_probs(lg3_c, stage2_diff_3l))
        if pd4_list is not None:
            pd4_list.append(compute_stage2_differential_probs(lg4_c, stage2_diff_4l))

    conformal_3l = _calibrate_single_arm_from_arrays(
        p3_list, sq3_list, Y_cal, M_cal, mode="3lead", has_lead4_val=False, combiner_cfg=combiner_3l,
        row_subset_masks=None, alpha_head=DEFAULT_ALPHA_HEAD, alpha_union_ste=alpha_union_ste_3l, alpha_union_isch=alpha_union_isch_3l,
        p_ste_diff_list=pd3_list, stage2_diff_cfg=stage2_diff_3l, alpha_veto=DEFAULT_ALPHA_VETO,
    )
    conformal_4l_always = _calibrate_single_arm_from_arrays(
        p4_list, sq4_list, Y_cal, M_cal, mode="4lead_always", has_lead4_val=True, combiner_cfg=combiner_4l,
        row_subset_masks=None, alpha_head=DEFAULT_ALPHA_HEAD, alpha_union_ste=alpha_union_ste_4l, alpha_union_isch=alpha_union_isch_4l,
        p_ste_diff_list=pd4_list, stage2_diff_cfg=stage2_diff_4l, alpha_veto=DEFAULT_ALPHA_VETO,
    )
    conformal_4l_routed = _calibrate_single_arm_from_arrays(
        p4_list, sq4_list, Y_cal, M_cal, mode="4lead_regime_a_routed", has_lead4_val=True, combiner_cfg=combiner_4l,
        row_subset_masks=esc_masks, alpha_head=DEFAULT_ALPHA_HEAD, alpha_union_ste=alpha_union_ste_4l, alpha_union_isch=alpha_union_isch_4l,
        p_ste_diff_list=pd4_list, stage2_diff_cfg=stage2_diff_4l, alpha_veto=DEFAULT_ALPHA_VETO,
    )

    # 4. Save New Best-SQI Calibrated Checkpoint (neural weights FROZEN bit-for-bit; preserves v4.0.0 checkpoint!)
    new_ckpt = dict(ckpt_raw)
    new_ckpt["version"] = "4.0.1-best-sqi-calibrated"
    new_ckpt["capture_mode"] = "best_sqi_2.5s_fb_5s"
    new_ckpt["sqi_fallback_thr"] = float(sqi_fallback_thr)
    new_ckpt["sqi_fallback_mean_thr_4l"] = float(sqi_fallback_mean_thr_4l)
    new_ckpt["sqi_fallback_mean_thr_3l"] = float(sqi_fallback_mean_thr_3l)
    new_ckpt["source_v4_sha256"] = old_sha
    new_ckpt["logit_combiner_4lead"] = combiner_4l
    new_ckpt["logit_combiner_3lead"] = combiner_3l
    new_ckpt["stage2_diff_4lead"] = stage2_diff_4l
    new_ckpt["stage2_diff_3lead"] = stage2_diff_3l
    new_ckpt["routing_policy_regime_a"] = routing_policy_a
    new_ckpt["conformal_2d_3lead"] = conformal_3l
    new_ckpt["conformal_2d_4lead_always"] = conformal_4l_always
    new_ckpt["conformal_2d_4lead_routed"] = conformal_4l_routed

    out_ckpt_path = os.path.join(out_weights_dir, out_ckpt_name)
    tmp_ck = f"{out_ckpt_path}.tmp.{os.getpid()}"
    torch.save(new_ckpt, tmp_ck)
    os.replace(tmp_ck, out_ckpt_path)
    with open(out_ckpt_path, "rb") as fh:
        new_sha = hashlib.sha256(fh.read()).hexdigest()
    if on_checkpoint_saved is not None:
        on_checkpoint_saved()

    # 5. Untouched MIMIC F8 `DEV-EVAL` Before (`fixed_2.5s`) -> After (`best_sqi_2.5s_fb_5s`) Audit
    ptb_evl_m, f8_evl_rows, Y_ev_all, _M_ev_all, meta_f8_ev = _split_indices("dev_eval")
    n_ptb_ev = int(ptb_evl_m.sum())
    print(f"[recal-v4] Auditing Before (fixed_2.5s) -> After (best_sqi_2.5s_fb_5s) on untouched DEV-EVAL (n={len(Y_ev_all):,})...", flush=True)
    _, _, lg4_ev_old, sq4_ev_old, _ = _stream_infer_split(ptb_evl_m, f8_evl_rows, mode="fixed_2.5s")
    _, _, lg4_ev_new, sq4_ev_new, ev_fb_pct = _stream_infer_split(ptb_evl_m, f8_evl_rows, mode="best_sqi_2.5s_fb_5s")

    # Isolate MIMIC Fold 8 DEV-EVAL slice for BER / Pericarditis / Old Scar / Pure-Normal comparison
    Y_m = Y_ev_all[n_ptb_ev:]
    _, _, aux_ev = build_mimic_6head_labels_deterministic(meta_f8_ev, split_confounder_head=split_conf)
    m_ctrl = aux_ev["is_control"]
    m_ac = aux_ev["is_definite_acute_mi"]
    m_ste = Y_m[:, 0] == 1.0
    m_ber = (Y_m[:, 4] == 1.0) & m_ctrl
    m_peric = (Y_m[:, 5] == 1.0) & m_ctrl
    m_old = (Y_m[:, 2] == 1.0) & (Y_m[:, 0] == 0.0) & (Y_m[:, 1] == 0.0)
    m_norm = aux_ev["is_pure_normal"]

    def _audit_slice(lg4_m: np.ndarray, sq4_m: np.ndarray, comb_cfg: Any, s2_cfg: Any, conf_cfg: Any) -> Dict[str, float]:
        p4 = apply_logit_combiner(lg4_m, comb_cfg)
        pd4 = compute_stage2_differential_probs(lg4_m, s2_cfg) if (s2_cfg and s2_cfg.get("enabled")) else None
        tri = apply_clinical_triage(p4, sq4_m, conf_cfg, has_lead4=np.ones(len(p4), dtype=bool), p_ste_diff=pd4)
        keep_c = m_ste | m_ctrl
        keep_b = m_ste | m_ber
        return {
            "auroc_ste_vs_ctrl": round(float(calc_auroc(m_ste[keep_c].astype(np.int64), p4[keep_c, 0])), 4),
            "auroc_ste_vs_ber": round(float(calc_auroc(m_ste[keep_b].astype(np.int64), (pd4 if pd4 is not None else p4[:, 0])[keep_b])), 4),
            "acute_cov_pct": round(100.0 * (1.0 - float(tri["pred_safe"][m_ac].mean())), 2),
            "acute_ri_sens_pct": round(100.0 * float(tri["pred_alert"][m_ac].mean()), 2),
            "ctrl_ro_spec_pct": round(100.0 * float(tri["pred_safe"][m_ctrl].mean()), 2),
            "ctrl_ri_spec_pct": round(100.0 * (1.0 - float(tri["pred_alert"][m_ctrl].mean())), 2),
            "norm_clear_pct": round(100.0 * float(tri["pred_safe"][m_norm].mean()), 2),
            "sqi_fail_pct": round(100.0 * float((~tri["gate_pass"]).mean()), 2),
            "ber_fa_pct": round(100.0 * float(tri["pred_alert"][m_ber].mean()), 2),
            "peric_safe_pct": round(100.0 * float(tri["pred_safe"][m_peric].mean()), 2),
            "old_scar_fa_pct": round(100.0 * float(tri["pred_alert"][m_old].mean()), 2),
        }

    before_m = _audit_slice(lg4_ev_old[n_ptb_ev:], sq4_ev_old[n_ptb_ev:], old_comb4, old_s2_4, old_c4_always)
    after_m = _audit_slice(lg4_ev_new[n_ptb_ev:], sq4_ev_new[n_ptb_ev:], combiner_4l, stage2_diff_4l, conformal_4l_always)

    report = {
        "suite": "AsyncWatchNet-v4 Best-SQI (`2.5s -> 5.0s`) Zero-Retraining Conformal Recalibration",
        "source_checkpoint_sha256": old_sha,
        "output_checkpoint_filename": out_ckpt_name,
        "output_checkpoint_sha256": new_sha,
        "capture_mode": "best_sqi_2.5s_fb_5s",
        "sqi_fallback_thr": float(sqi_fallback_thr),
        "dev_eval_4l_5s_fallback_pct": round(ev_fb_pct, 2),
        "old_t_safe_4l": old_c4_always.get("unified_acute_triage", {}),
        "new_t_safe_4l": conformal_4l_always.get("unified_acute_triage", {}),
        "mimic_f8_deveval_before_fixed25": before_m,
        "mimic_f8_deveval_after_bestsqi": after_m,
        "test_vault_status": "SEALED (PTB-XL Fold 10, US Georgia G12EC, MIMIC Fold 9, Chapman 45k untouched)",
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    json_name = "asyncwatchnet_bestsqi_recal_deveval_report.json"
    json_path = os.path.join(out_artifacts_dir, json_name)
    tmp_j = f"{json_path}.tmp.{os.getpid()}"
    with open(tmp_j, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    os.replace(tmp_j, json_path)
    report["json_artifact"] = json_name
    return report



def print_bestsqi_recal_summary(rep: Dict[str, Any]) -> None:
    """Print crisp Before (fixed_2.5s) -> After (best_sqi_2.5s_fb_5s) DEV-EVAL summary."""
    b = rep.get("mimic_f8_deveval_before_fixed25", {})
    a = rep.get("mimic_f8_deveval_after_bestsqi", {})
    print(f"\n=== {rep.get('suite', 'V4 Best-SQI Recalibration')} ({rep.get('elapsed_seconds', 0):.1f}s) ===")
    print(
        f"  Checkpoint : {rep.get('output_checkpoint_filename', '')} "
        f"(sha256={str(rep.get('output_checkpoint_sha256', ''))[:12]}...; neural weights FROZEN)"
    )
    print(f"  5.0s Fallback Rate (DEV-EVAL): {rep.get('dev_eval_4l_5s_fallback_pct', 0.0):.2f}%")
    print("\n--- Untouched MIMIC F8 `DEV-EVAL` (fixed_2.5s -> best_sqi_2.5s_fb_5s) ---")
    for lbl, key, fmt in (
        ("4L STE vs. Ctrl AUROC", "auroc_ste_vs_ctrl", "{:.4f}"),
        ("4L STE vs. BER AUROC", "auroc_ste_vs_ber", "{:.4f}"),
        ("Acute STEMI Coverage (T-)", "acute_cov_pct", "{:.2f}%"),
        ("Acute STEMI Rule-In (T+)", "acute_ri_sens_pct", "{:.2f}%"),
        ("All-Ctrl Rule-Out Spec (T-)", "ctrl_ro_spec_pct", "{:.2f}%"),
        ("All-Ctrl Rule-In Spec (T+)", "ctrl_ri_spec_pct", "{:.2f}%"),
        ("Pure-Normal Clear (T-)", "norm_clear_pct", "{:.2f}%"),
        ("SQI Gate Failure Rate", "sqi_fail_pct", "{:.2f}%"),
        ("BER False Acute Alert (T+)", "ber_fa_pct", "{:.2f}%"),
        ("Pericarditis Safe Clear (T-)", "peric_safe_pct", "{:.2f}%"),
        ("Old Scar False Alert (T+)", "old_scar_fa_pct", "{:.2f}%"),
    ):
        print(f"  {lbl:30s} : {fmt.format(b.get(key, float('nan')))} -> {fmt.format(a.get(key, float('nan')))}")
    print(f"\n  [LOCKED TEST VAULT] {rep.get('test_vault_status', 'SEALED')}")



class RecalibrateCommand(Command):
    name = "recalibrate"
    help = "Re-fit the 3-zone triage probability thresholds (Alert / Indeterminate / Safe) on an existing frozen checkpoint without retraining weights."
    stage = CommandStage.CALIBRATION
    tier = CommandTier.ADVANCED
    make_target = "recalibrate"
    default_gpu = "L4"
    memory_gb = 32
    timeout_s = 2400
    expected_outputs = (
        ("{out_weights_dir_vol}/asyncwatchnet_bestsqi_clinical.pt", "{out_weights_dir}/asyncwatchnet_bestsqi_clinical.pt"),
        ("artifacts/asyncwatchnet_bestsqi_recal_deveval_report.json", "{out_dir}/asyncwatchnet_bestsqi_recal_deveval_report.json"),
    )

    @classmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        add_runtime_args(parser, default_provider="modal", gpu_hint="L4")
        add_checkpoint_arg(parser, help_text="Frozen source clinical checkpoint path.")
        parser.add_argument("--out-weights-dir", default="weights", help="Output directory for recalibrated checkpoint.")
        parser.add_argument(
            "--sqi-fallback-thr",
            type=float,
            default=DEFAULT_SQI_FALLBACK_THR,
            help="Min-lead SQI threshold below which 2.5s falls back to 5.0s.",
        )

    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        from ...adapters.providers import run_recalibrate_bestsqi_on_modal
        from ..runtime import resolve_device

        shared_kwargs = {
            "checkpoint_path": args.checkpoint,
            "out_weights_dir": args.out_weights_dir,
            "out_artifacts_dir": args.out_dir,
            "sqi_fallback_thr": args.sqi_fallback_thr,
        }
        if use_modal:
            report = run_recalibrate_bestsqi_on_modal(gpu=args.gpu, env_file=args.env_file, **shared_kwargs)
        else:
            report = recalibrate_best_sqi(
                cache_dir=args.cache_dir,
                device=resolve_device(args.device),
                packed_mimic_dir=args.packed_dir,
                **shared_kwargs,
            )
        print_bestsqi_recal_summary(report)
        print(
            f"\n[OK] Completed Best-SQI conformal recalibration in {time.time() - t0:.1f}s -> "
            f"weights='{os.path.abspath(args.out_weights_dir)}', artifacts='{os.path.abspath(args.out_dir)}'"
        )
        return 0

