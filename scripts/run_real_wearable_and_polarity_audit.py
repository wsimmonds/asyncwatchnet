#!/usr/bin/env python3
"""Reproducible local zero-shot audit on real human wearable datasets (SJLIFE n=243, wECGdb n=92/64) & LeadPolarityGuardNet."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from scipy.signal import resample_poly
from scipy.stats import beta as beta_dist

from asyncwatchnet.app.calibration.capture import (
    BestSQIFallbackConfig,
    infer_best_sqi_fb_5s,
    select_best_sqi_windows_gpu,
)
from asyncwatchnet.core.models.clinical import load_clinical_checkpoint
from asyncwatchnet.core.models.polarity_guard import (
    PolarityStatus,
    load_polarity_guard_checkpoint,
    run_polarity_guard_prefilter,
)
from asyncwatchnet.core.signal.beats import extract_base_beats_and_features_gpu
from asyncwatchnet.core.triage.conformal import calc_auroc
from asyncwatchnet.core.triage.routing import merge_s3_s4_escalation, route_3l_to_4l_regime_a
from asyncwatchnet.core.triage.safety import (
    apply_clinical_triage,
    apply_logit_combiner,
    compute_stage2_differential_probs,
)


def _count_polarity_status_subset(
    statuses: List[PolarityStatus],
    mask: np.ndarray,
    targets: Tuple[PolarityStatus, ...],
) -> int:
    """Count samples matching `mask` whose `PolarityStatus` is in `targets`."""
    return sum(1 for st, keep in zip(statuses, mask, strict=True) if bool(keep) and st in targets)


def clopper_pearson_ci95(k: int, n: int) -> Tuple[float, float]:
    """Exact two-sided Clopper-Pearson 95% binomial CI in percent."""
    if n <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k <= 0 else float(beta_dist.ppf(0.025, k, n - k + 1)) * 100.0
    hi = 100.0 if k >= n else float(beta_dist.ppf(0.975, k + 1, n - k)) * 100.0
    return (round(lo, 2), round(hi, 2))


def _read_xlsx_stdlib(xlsx_bytes: bytes) -> List[List[str]]:
    """Read sheet1 of an .xlsx file using Python stdlib only (no openpyxl required)."""
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as zf:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))  # noqa: S314
            for si in root.findall("x:si", ns):
                txt = "".join(t.text or "" for t in si.findall(".//x:t", ns))
                shared.append(txt)
        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))  # noqa: S314
        rows: List[List[str]] = []
        for row_el in sheet_root.findall(".//x:sheetData/x:row", ns):
            cells: Dict[int, str] = {}
            for c in row_el.findall("x:c", ns):
                ref = c.attrib.get("r", "")
                col_letters = re.match(r"([A-Z]+)", ref)
                if not col_letters:
                    continue
                col_idx = 0
                for ch in col_letters.group(1):
                    col_idx = col_idx * 26 + (ord(ch) - ord("A") + 1)
                col_idx -= 1
                ctype = c.attrib.get("t", "")
                v_el = c.find("x:v", ns)
                if v_el is None or v_el.text is None:
                    val = ""
                elif ctype == "s":
                    val = shared[int(v_el.text)]
                else:
                    val = v_el.text
                cells[col_idx] = val
            if cells:
                mx = max(cells.keys()) + 1
                rows.append([cells.get(i, "") for i in range(mx)])
    return rows


def _resample_to_250hz(sig: np.ndarray, fs_in: int) -> np.ndarray:
    """Resample `(..., T)` signal from `fs_in` Hz to `250` Hz cleanly."""
    if fs_in == 250:
        return sig.astype(np.float32)
    if fs_in == 500:
        return resample_poly(sig, up=1, down=2, axis=-1).astype(np.float32)
    if fs_in == 512:
        return resample_poly(sig, up=125, down=256, axis=-1).astype(np.float32)
    from math import gcd
    g = gcd(250, int(fs_in))
    return resample_poly(sig, up=250 // g, down=int(fs_in) // g, axis=-1).astype(np.float32)


def _crop_or_pad_2500(sig_1d: np.ndarray, target_len: int = 2500) -> np.ndarray:
    s = np.asarray(sig_1d, dtype=np.float32).reshape(-1)
    if len(s) >= target_len:
        # Take clean central 10 s (or first 10 s if length == 2500)
        start = (len(s) - target_len) // 2 if len(s) > target_len + 500 else 0
        return s[start : start + target_len].copy()
    out = np.zeros(target_len, dtype=np.float32)
    out[: len(s)] = s
    return out


def _select_best_10s_from_30s(sig_1d: np.ndarray, target_len: int = 2500) -> np.ndarray:
    """Take the central 10 s (or cleanest 10 s) of a 30 s 250 Hz Apple Watch strip."""
    s = np.asarray(sig_1d, dtype=np.float32).reshape(-1)
    if len(s) <= target_len:
        return _crop_or_pad_2500(s, target_len)
    # 500-sample stride windows, pick lowest MAD-of-diff / reasonable variance (cleanest 10 s)
    # Using exact 10 s center [5s..15s] or sliding? Check variance stability:
    best_st = (len(s) - target_len) // 2
    best_score = -1e9
    for st in range(0, len(s) - target_len + 1, 250):
        seg = s[st : st + target_len]
        sd = float(np.std(seg))
        if sd < 0.02 or sd > 3.0:
            continue
        # Favor clean QRS amplitude without extreme spikes
        p99 = float(np.percentile(np.abs(seg - np.median(seg)), 99))
        p50 = float(np.percentile(np.abs(seg - np.median(seg)), 50)) + 1e-4
        sc = min(p99 / p50, 25.0) - 0.15 * float(np.max(np.abs(seg)))
        if sc > best_score:
            best_score = sc
            best_st = st
    return s[best_st : best_st + target_len].copy()


def _load_sjlife_pairs(sjlife_zip: str) -> Dict[str, Any]:
    """Load all 243 paired clinical GE MUSE 12-lead (4.88 uV/LSB) + live Apple Watch S7 (512 Hz, uV)."""
    with zipfile.ZipFile(sjlife_zip, "r") as zf:
        root_prefix = zf.namelist()[0].split("/")[0]
        csv_name = f"{root_prefix}/shared_paired_data_243.csv"
        df = pd.read_csv(io.BytesIO(zf.read(csv_name)))
        n = len(df)
        x4_clin = np.zeros((n, 4, 2500), dtype=np.float32)
        x4_apple = np.zeros((n, 4, 2500), dtype=np.float32)
        pids: List[str] = []

        for i, row in df.iterrows():
            pids.append(str(row["sudoID"]))
            c_rel = str(row["clinical_loc_ECG_243"])
            a_rel = str(row["apple_loc_ECG_243"])
            c_path = f"{root_prefix}/{c_rel}"
            if c_path not in zf.NameToInfo:
                c_path = c_path.replace("apple_ecg_", "clinical_ecg_")
            a_path = f"{root_prefix}/{a_rel}"
            if a_path not in zf.NameToInfo:
                a_path = a_path.replace("clinical_ecg_", "apple_ecg_")

            # Clinical 12-lead: (1, 12, 5000) @ 500 Hz, GE MUSE 4.88 uV/LSB -> mV
            c_raw = np.load(io.BytesIO(zf.read(c_path))).reshape(12, -1).astype(np.float32) * (4.88 / 1000.0)
            c_250 = _resample_to_250hz(c_raw, 500)[:, :2500]
            # Standard 12-lead order: I(0), II(1), III(2), aVR(3), aVL(4), aVF(5), V1(6), V2(7), V3(8), V4(9), V5(10), V6(11)
            lead_i = c_250[0]
            lead_iii = c_250[2]
            wct_shift = (2.0 * lead_i + lead_iii) / 3.0
            cr2 = c_250[7] + wct_shift
            cr4 = c_250[9] + wct_shift
            x4_clin[i] = np.stack([lead_i, lead_iii, cr2, cr4], axis=0)

            # Apple Watch S7: (15360,) @ 512 Hz in uV -> mV
            a_raw = np.load(io.BytesIO(zf.read(a_path))).reshape(-1).astype(np.float32) / 1000.0
            a_250 = _resample_to_250hz(a_raw, 512)
            a_10s = _select_best_10s_from_30s(a_250, 2500)
            a_10s = a_10s - float(np.median(a_10s))
            x4_apple[i] = np.stack([a_10s, lead_iii, cr2, cr4], axis=0)

    return {"pids": pids, "x4_clin": x4_clin, "x4_apple": x4_apple}


def _load_wecgdb(wecg_zip: str) -> Dict[str, Any]:
    """Load all 92 wECGdb participants (clinical 12-lead CR2/CR4 n=92; paired clinical & wearable CR3/CR5 n=64)."""
    with zipfile.ZipFile(wecg_zip, "r") as zf:
        xrows = _read_xlsx_stdlib(zf.read("wECG_dataset/participant_info.xlsx"))
        # Two-row header: row 0 = category, row 1 = exact column names (col 0 = Dataset #, 3=AMI, 4=STEMI, 5=NSTEMI, 7=LBBB, 8=RBBB, 10=Myocarditus)
        meta_by_idx: Dict[int, Dict[str, int]] = {}
        for r in xrows[2:]:
            if not r or not str(r[0]).strip().isdigit():
                continue
            ds_id = int(str(r[0]).strip())
            def _b(idx_c: int, row=r) -> int:
                return 1 if (idx_c < len(row) and str(row[idx_c]).strip() == "1") else 0
            meta_by_idx[ds_id] = {
                "ami": _b(3),
                "stemi": _b(4),
                "nstemi": _b(5),
                "cond": _b(6),
                "lbbb": _b(7),
                "rbbb": _b(8),
                "myocarditis": _b(10),
                "af": _b(11),
                "prior_mi": _b(15),
            }

        mats = sorted([n for n in zf.namelist() if n.endswith(".mat")])
        clin92_x4: List[np.ndarray] = []
        clin92_meta: List[Dict[str, Any]] = []

        pair64_clin_x4: List[np.ndarray] = []
        pair64_wear_x4: List[np.ndarray] = []
        pair64_meta: List[Dict[str, Any]] = []

        for mname in mats:
            num = int(re.search(r"dataset_(\d+)\.mat", mname).group(1))
            d = sio.loadmat(io.BytesIO(zf.read(mname)), simplify_cells=True)
            xl = meta_by_idx.get(num, {})
            diag = d["info"]["diagnosis"]
            is_mi_flag = str(diag.get("MI", "")).strip().lower() == "yes"
            is_other = str(diag.get("other_diseases", "")).strip().lower() == "yes"
            is_cond = str(diag.get("conduction_disorder", "")).strip().lower() == "yes"

            is_stemi = bool(xl.get("stemi", 0))
            is_nstemi = bool(xl.get("nstemi", 0))
            is_ami = bool(xl.get("ami", 0)) or is_stemi or is_nstemi or is_mi_flag
            is_myocard = bool(xl.get("myocarditis", 0))
            is_rbbb = bool(xl.get("rbbb", 0))
            is_healthy = (not is_mi_flag) and (not is_other) and (not is_cond) and (not is_ami)
            row_txt = str(xl)

            # Pick first available 12-lead reference for clinical n=92 (LA_A -> LA_A_self -> LA_V3 -> LA_V5)
            ref12 = None
            for slot in ("LA_A", "LA_A_self", "LA_V3", "LA_V5"):
                if str(d[slot]["data_availability"]).strip().lower() == "yes":
                    ref12 = np.asarray(d[slot]["reference_12_lead"], dtype=np.float32)
                    break
            if ref12 is None:
                continue

            # Resample 500 Hz -> 250 Hz, take 10 s (2500 samples)
            ref_250 = _resample_to_250hz(ref12.T, int(d["info"]["Fs"]))
            ref_10s = np.stack([_crop_or_pad_2500(ref_250[c], 2500) for c in range(12)], axis=0)
            li, liii = ref_10s[0], ref_10s[2]
            wct = (2.0 * li + liii) / 3.0
            cr2 = ref_10s[7] + wct
            cr4 = ref_10s[9] + wct
            clin92_x4.append(np.stack([li, liii, cr2, cr4], axis=0))
            rec_m = {
                "id": num,
                "is_stemi": bool(is_stemi),
                "is_nstemi": bool(is_nstemi),
                "is_ami": bool(is_ami),
                "is_myocarditis": bool(is_myocard),
                "is_rbbb": bool(is_rbbb),
                "is_healthy": bool(is_healthy),
                "is_ctrl": bool(not is_ami),
                "row_txt": row_txt,
            }
            clin92_meta.append(rec_m)

            # Paired n=64: requires (LA_A or LA_A_self) AND LA_V3 AND LA_V5
            a_slot = "LA_A" if str(d["LA_A"]["data_availability"]).strip().lower() == "yes" else (
                "LA_A_self" if str(d["LA_A_self"]["data_availability"]).strip().lower() == "yes" else None
            )
            has_v3 = str(d["LA_V3"]["data_availability"]).strip().lower() == "yes"
            has_v5 = str(d["LA_V5"]["data_availability"]).strip().lower() == "yes"
            if a_slot is not None and has_v3 and has_v5:
                fs_in = int(d["info"]["Fs"])
                # Clinical paired CR3/CR5 from LA_A reference
                cr3_c = ref_10s[8] + wct
                cr5_c = ref_10s[10] + wct
                pair64_clin_x4.append(np.stack([li, liii, cr3_c, cr5_c], axis=0))

                # Real wearable asynchronous slots:
                # LA_A: wECG[:, 0] = I, wECG[:, 1] = LA - A = -III -> wIII = -wECG[:, 1]
                wa = _resample_to_250hz(np.asarray(d[a_slot]["wECG"], dtype=np.float32).T, fs_in)
                wv3 = _resample_to_250hz(np.asarray(d["LA_V3"]["wECG"], dtype=np.float32).T, fs_in)
                wv5 = _resample_to_250hz(np.asarray(d["LA_V5"]["wECG"], dtype=np.float32).T, fs_in)

                wi = _crop_or_pad_2500(wa[0], 2500)
                wiii = _crop_or_pad_2500(-wa[1], 2500)
                # Asynchronous chest slots from separate LA_V3 and LA_V5 acquisitions: CR_k = I_k - (LA - V_k)
                wcr3 = _crop_or_pad_2500(wv3[0] - wv3[1], 2500)
                wcr5 = _crop_or_pad_2500(wv5[0] - wv5[1], 2500)
                pair64_wear_x4.append(np.stack([wi, wiii, wcr3, wcr5], axis=0))
                pair64_meta.append(rec_m)

    return {
        "clin92_x4": np.stack(clin92_x4, axis=0),
        "clin92_meta": pd.DataFrame(clin92_meta),
        "pair64_clin_x4": np.stack(pair64_clin_x4, axis=0),
        "pair64_wear_x4": np.stack(pair64_wear_x4, axis=0),
        "pair64_meta": pd.DataFrame(pair64_meta),
    }


def _infer_regime_a(
    models: List[torch.nn.Module],
    c4_always: Dict[str, Any],
    c4_routed: Dict[str, Any],
    c3: Dict[str, Any],
    routing_policy: Dict[str, Any],
    raw_ck: Dict[str, Any],
    x4_10s: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Run exact `best_sqi_2.5s_fb_5s` Regime-A adaptive 3->4L inference on `(N, 4, 2500)` 10 s strips."""
    fb_cfg = BestSQIFallbackConfig.from_checkpoint(raw_ck)

    lg3, sq3, _ = infer_best_sqi_fb_5s(
        models, x4_10s[:, :3, :], device=device, batch_size=128, config=fb_cfg,
    )
    lg4, sq4, _ = infer_best_sqi_fb_5s(
        models, x4_10s, device=device, batch_size=128, config=fb_cfg,
    )

    comb4 = raw_ck.get("logit_combiner_4lead") or c4_always.get("logit_combiner")
    comb3 = raw_ck.get("logit_combiner_3lead") or c3.get("logit_combiner")
    p3 = apply_logit_combiner(lg3, comb3)
    p4 = apply_logit_combiner(lg4, comb4)
    s2_3 = raw_ck.get("stage2_diff_3lead") or c3.get("stage2_diff")
    s2_4 = raw_ck.get("stage2_diff_4lead") or c4_always.get("stage2_diff")
    pd3 = compute_stage2_differential_probs(lg3, s2_3) if (s2_3 and s2_3.get("enabled")) else None
    pd4 = compute_stage2_differential_probs(lg4, s2_4) if (s2_4 and s2_4.get("enabled")) else None

    esc = route_3l_to_4l_regime_a(p3, sq3[:, :3], routing_policy)
    tri3 = apply_clinical_triage(p3, sq3[:, :3], c3, has_lead4=None, p_ste_diff=pd3)
    tri4_r = apply_clinical_triage(p4, sq4, c4_routed, has_lead4=np.ones(len(x4_10s), dtype=bool), p_ste_diff=pd4)
    tri4_a = apply_clinical_triage(p4, sq4, c4_always, has_lead4=np.ones(len(x4_10s), dtype=bool), p_ste_diff=pd4)

    merged_tri, p_adap, _pd_adap, eff_s4 = merge_s3_s4_escalation(
        tri3, tri4_r, esc, p3, p4, pd3=pd3, pd4=pd4
    )
    lg_adap = np.where(eff_s4[:, None], lg4, lg3)
    uni_score = np.maximum(p_adap[:, 0], p_adap[:, 1])

    return {
        "lg3": lg3, "lg4": lg4, "lg_adap": lg_adap,
        "p3": p3, "p4": p4, "p_adap": p_adap,
        "uni_score": uni_score,
        "zone": merged_tri["zone"],
        "reason": merged_tri["reason"],
        "escalation_outcome": merged_tri["escalation_outcome"],
        "effective_s4_mask": eff_s4,
        "pred_safe": merged_tri["pred_safe"],
        "pred_alert": merged_tri["pred_alert"],
        "pred_indet": merged_tri["pred_indet"],
        "tri4_always": tri4_a,
        "esc": esc, "sq4": sq4,
    }


def _eval_wecg_arm(res: Dict[str, Any], meta: pd.DataFrame) -> Dict[str, Any]:
    m_stemi = meta["is_stemi"].values.astype(bool)
    m_ami = meta["is_ami"].values.astype(bool)
    m_ctrl = meta["is_ctrl"].values.astype(bool)
    m_hlth = meta["is_healthy"].values.astype(bool)
    m_rbbb = meta["is_rbbb"].values.astype(bool) & m_ctrl
    m_myo = meta["is_myocarditis"].values.astype(bool)

    uni = res["uni_score"]
    safe = res["pred_safe"]
    alert = res["pred_alert"]

    def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
        k = pos | neg
        if int(pos.sum()) == 0 or int(neg.sum()) == 0:
            return float("nan")
        return round(float(calc_auroc(pos[k].astype(np.int64), uni[k])), 4)

    stemi_n = int(m_stemi.sum())
    stemi_cov_k = int((~safe[m_stemi]).sum())
    stemi_ri_k = int(alert[m_stemi].sum())
    ctrl_n = int(m_ctrl.sum())
    ctrl_no_alert_k = int((~alert[m_ctrl]).sum())
    hlth_n = int(m_hlth.sum())
    hlth_no_alert_k = int((~alert[m_hlth]).sum())
    rbbb_n = int(m_rbbb.sum())
    rbbb_fa_k = int(alert[m_rbbb].sum())
    myo_n = int(m_myo.sum())
    myo_safe_k = int(safe[m_myo].sum())

    return {
        "n_total": len(meta),
        "n_stemi": stemi_n,
        "n_ami": int(m_ami.sum()),
        "n_ctrl": ctrl_n,
        "n_healthy": hlth_n,
        "n_rbbb_ctrl": rbbb_n,
        "n_myocarditis": myo_n,
        "stemi_uni_auroc": _auc(m_stemi, m_ctrl),
        "ami_vs_ctrl_auroc": _auc(m_ami, m_ctrl),
        "ami_vs_hlth_auroc": _auc(m_ami, m_hlth),
        "stemi_cov_count": [stemi_cov_k, stemi_n],
        "stemi_cov_pct": round(100.0 * stemi_cov_k / max(stemi_n, 1), 1),
        "stemi_cov_ci95": list(clopper_pearson_ci95(stemi_cov_k, stemi_n)),
        "stemi_ri_count": [stemi_ri_k, stemi_n],
        "stemi_ri_pct": round(100.0 * stemi_ri_k / max(stemi_n, 1), 1),
        "stemi_ri_ci95": list(clopper_pearson_ci95(stemi_ri_k, stemi_n)),
        "ctrl_tplus_spec_count": [ctrl_no_alert_k, ctrl_n],
        "ctrl_tplus_spec_pct": round(100.0 * ctrl_no_alert_k / max(ctrl_n, 1), 1),
        "ctrl_tplus_spec_ci95": list(clopper_pearson_ci95(ctrl_no_alert_k, ctrl_n)),
        "hlth_tplus_spec_count": [hlth_no_alert_k, hlth_n],
        "hlth_tplus_spec_pct": round(100.0 * hlth_no_alert_k / max(hlth_n, 1), 1),
        "hlth_tplus_spec_ci95": list(clopper_pearson_ci95(hlth_no_alert_k, hlth_n)),
        "rbbb_fa_count": [rbbb_fa_k, rbbb_n],
        "myocarditis_safe_count": [myo_safe_k, myo_n],
    }


def _extract_beats3_sqi3_best(x4_10s: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Extract central/best 2.5 s `(N, 3, 200)` median beats & `(N, 3)` Beat-SQIs for PolarityGuardNet."""
    # Evaluate 4 windows across the 10 s strip (matching best-SQI crop) and pick highest min-SQI per lead
    x3 = x4_10s[:, :3, :]
    n = len(x3)
    best_seg = np.empty((n, 3, 625), dtype=np.float32)
    best_sq = np.full((n, 3), -1.0, dtype=np.float32)
    best_b3 = np.zeros((n, 3, 200), dtype=np.float32)

    for st in (0, 625, 1250, 1875):
        seg = torch.from_numpy(np.ascontiguousarray(x3[:, :, st : st + 625], dtype=np.float32)).to(device)
        b_full, _, sq = extract_base_beats_and_features_gpu(seg)
        # Raw 3 leads: I (0), III (2), Raw_CR2 (8) -> wait: in 3-lead mode extract_v3_beats outputs 10 channels where [0]=I, [2]=III, [8]=Raw_CR2
        b3 = torch.stack([b_full[:, 0, :], b_full[:, 2, :], b_full[:, 8, :]], dim=1).cpu().numpy()
        sq_np = sq[:, :3].cpu().numpy()
        for c in range(3):
            better = sq_np[:, c] > best_sq[:, c]
            best_sq[better, c] = sq_np[better, c]
            best_b3[better, c] = b3[better, c]
            best_seg[better, c] = x3[better, c, st : st + 625]
    return best_b3, best_sq


def run_audit(
    checkpoint_path: str,
    pg_ckpt_path: str,
    cache_dir: str,
    out_json_path: str,
    version_tag: str = "v4_3",
) -> Dict[str, Any]:
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[wearable-audit] Device={device} | ckpt={checkpoint_path} | pg={pg_ckpt_path}", flush=True)

    with open(checkpoint_path, "rb") as fh:
        v4_sha = hashlib.sha256(fh.read()).hexdigest()
    with open(pg_ckpt_path, "rb") as fh:
        pg_sha = hashlib.sha256(fh.read()).hexdigest()

    models, c4_always, c4_routed, c3, routing_policy, ckpt, v4_sha = load_clinical_checkpoint(checkpoint_path, device=device)
    pg_model, pg_thrs, pg_ck = load_polarity_guard_checkpoint(pg_ckpt_path, device=device)

    sjlife = _load_sjlife_pairs(os.path.join(cache_dir, "sjlife.zip"))
    wecg = _load_wecgdb(os.path.join(cache_dir, "wECG_dataset.zip"))

    # 1. SJLIFE (N=243 paired clinical + live Apple Watch S7)
    res_sj_clin = _infer_regime_a(models, c4_always, c4_routed, c3, routing_policy, ckpt, sjlife["x4_clin"], device)
    res_sj_app = _infer_regime_a(models, c4_always, c4_routed, c3, routing_policy, ckpt, sjlife["x4_apple"], device)
    z_clin = np.where(res_sj_clin["pred_alert"], 2, np.where(res_sj_clin["pred_safe"], 0, 1))
    z_app = np.where(res_sj_app["pred_alert"], 2, np.where(res_sj_app["pred_safe"], 0, 1))
    conc_k = int((z_clin == z_app).sum())
    n_sj = len(sjlife["pids"])
    clin_safe_k = int(res_sj_clin["pred_safe"].sum())
    clin_alert_k = int(res_sj_clin["pred_alert"].sum())
    app_safe_k = int(res_sj_app["pred_safe"].sum())
    app_alert_k = int(res_sj_app["pred_alert"].sum())
    delta_l0 = float(np.median(res_sj_app["lg_adap"][:, 0] - res_sj_clin["lg_adap"][:, 0]))

    sj_summary = {
        "n_pairs": n_sj,
        "clin_safe_count": [clin_safe_k, n_sj],
        "clin_safe_pct": round(100.0 * clin_safe_k / n_sj, 1),
        "clin_alert_count": [clin_alert_k, n_sj],
        "clin_alert_pct": round(100.0 * clin_alert_k / n_sj, 1),
        "clin_alert_ci95": list(clopper_pearson_ci95(clin_alert_k, n_sj)),
        "apple_med_p0": round(float(np.median(res_sj_app["p_adap"][:, 0])), 4),
        "apple_safe_count": [app_safe_k, n_sj],
        "apple_safe_pct": round(100.0 * app_safe_k / n_sj, 1),
        "apple_alert_count": [app_alert_k, n_sj],
        "apple_alert_pct": round(100.0 * app_alert_k / n_sj, 1),
        "apple_alert_ci95": list(clopper_pearson_ci95(app_alert_k, n_sj)),
        "delta_l0_med": round(delta_l0, 3),
        "zone_concordance_count": [conc_k, n_sj],
        "zone_concordance_pct": round(100.0 * conc_k / n_sj, 1),
        "zone_concordance_ci95": list(clopper_pearson_ci95(conc_k, n_sj)),
    }

    # 2. wECGdb (n=92 clinical CR2/CR4; n=64 paired clinical CR3/CR5; n=64 real wearable wI/wIII/wCR3/wCR5)
    res_w92 = _infer_regime_a(models, c4_always, c4_routed, c3, routing_policy, ckpt, wecg["clin92_x4"], device)
    res_w64_c = _infer_regime_a(models, c4_always, c4_routed, c3, routing_policy, ckpt, wecg["pair64_clin_x4"], device)
    res_w64_w = _infer_regime_a(models, c4_always, c4_routed, c3, routing_policy, ckpt, wecg["pair64_wear_x4"], device)

    wecg_summary = {
        "clinical_12l_cr2_cr4_n92": _eval_wecg_arm(res_w92, wecg["clin92_meta"]),
        "paired_clinical_cr3_cr5_n64": _eval_wecg_arm(res_w64_c, wecg["pair64_meta"]),
        "real_async_wearable_wi_wiii_wcr3_wcr5_n64": _eval_wecg_arm(res_w64_w, wecg["pair64_meta"]),
    }

    # 3. Decoupled LeadPolarityGuardNet zero-shot audit on SJLIFE & wECGdb (using exact best-SQI 2.5 s windows)
    x_sjc_25, _ = select_best_sqi_windows_gpu(sjlife["x4_clin"], 625, device=device, batch_size=128)
    x_sja_25, _ = select_best_sqi_windows_gpu(sjlife["x4_apple"], 625, device=device, batch_size=128)
    pg_sjc = run_polarity_guard_prefilter(x_sjc_25, device=device, guard_model=pg_model, thresholds=pg_thrs)
    pg_sja = run_polarity_guard_prefilter(x_sja_25, device=device, guard_model=pg_model, thresholds=pg_thrs)

    x_sja_inv = x_sja_25.copy()
    x_sja_inv[:, 0, :] *= -1.0
    pg_sja_inv = run_polarity_guard_prefilter(x_sja_inv, device=device, guard_model=pg_model, thresholds=pg_thrs)

    flagged_sj_pids = [sjlife["pids"][i] for i in np.flatnonzero(pg_sja["warn_lead_i_inverted"])]
    pid_286_prob = None
    if "PID_286" in sjlife["pids"]:
        pid_286_prob = round(float(pg_sja["p_lead_i_inverted"][sjlife["pids"].index("PID_286")]), 4)
    n_sj_inv_caught = int(pg_sja_inv["warn_lead_i_inverted"].sum())

    x_w92_25, _ = select_best_sqi_windows_gpu(wecg["clin92_x4"], 625, device=device, batch_size=128)
    x_w64_25, _ = select_best_sqi_windows_gpu(wecg["pair64_wear_x4"], 625, device=device, batch_size=128)
    pg_w92 = run_polarity_guard_prefilter(x_w92_25, device=device, guard_model=pg_model, thresholds=pg_thrs)
    pg_w64 = run_polarity_guard_prefilter(x_w64_25, device=device, guard_model=pg_model, thresholds=pg_thrs)

    x_w64_inv = x_w64_25.copy()
    x_w64_inv[:, 0, :] *= -1.0
    pg_w64_inv = run_polarity_guard_prefilter(x_w64_inv, device=device, guard_model=pg_model, thresholds=pg_thrs)
    n_w64_inv_caught = int(pg_w64_inv["warn_lead_i_inverted"].sum())
    m_w64_ami = wecg["pair64_meta"]["is_ami"].values.astype(bool)

    pg_summary = {
        "deveval_metrics": pg_ck.get("summary", {}).get("deveval_metrics", {}),
        "sjlife_n243_best_sqi": {
            "pure_clinical_false_warn_lead_i": int(pg_sjc["warn_lead_i_inverted"].sum()),
            "pure_clinical_false_warn_chest": int(pg_sjc["warn_chest_anomaly"].sum()),
            "live_apple_s7_flagged_pids": flagged_sj_pids,
            "pid_286_undocumented_inversion_prob": pid_286_prob,
            "live_apple_s7_warn_count": int(pg_sja["warn_lead_i_inverted"].sum()),
            "live_apple_s7_intentionally_inverted_caught_count": [n_sj_inv_caught, n_sj],
            "live_apple_s7_intentionally_inverted_caught_pct": round(100.0 * n_sj_inv_caught / n_sj, 1),
            "live_apple_s7_intentionally_inverted_ci95": list(clopper_pearson_ci95(n_sj_inv_caught, n_sj)),
        },
        "wecgdb_real_ami_wearable": {
            "clinical_12l_n92_false_warn_lead_i": int(pg_w92["warn_lead_i_inverted"].sum()),
            "clinical_12l_n92_false_warn_chest": int(pg_w92["warn_chest_anomaly"].sum()),
            "real_wearable_n64_false_warn_lead_i": int(pg_w64["warn_lead_i_inverted"].sum()),
            "real_wearable_n64_false_warn_chest": int(pg_w64["warn_chest_anomaly"].sum()),
            "real_wearable_ami_false_warn": _count_polarity_status_subset(
                pg_w64["status"],
                m_w64_ami,
                (PolarityStatus.WARN_LEAD_I_INVERTED, PolarityStatus.WARN_CHEST_HAND_SWAP_OR_INVERTED),
            ),
            "real_wearable_ami_insufficient_sqi": _count_polarity_status_subset(
                pg_w64["status"],
                m_w64_ami,
                (PolarityStatus.INSUFFICIENT_SQI,),
            ),
            "real_wearable_lead_i_inverted_caught_count": [n_w64_inv_caught, len(x_w64_25)],
            "real_wearable_lead_i_inverted_caught_pct": round(100.0 * n_w64_inv_caught / len(x_w64_25), 1),
            "real_wearable_lead_i_inverted_ci95": list(clopper_pearson_ci95(n_w64_inv_caught, len(x_w64_25))),
        },
    }

    payload = {
        "schema_version": f"asyncwatchnet_{version_tag}_real_wearable_and_polarity_guard_audit_v1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "checkpoints": {
            "model": {
                "filename": os.path.basename(checkpoint_path),
                "version": ckpt.get("version", version_tag),
                "sha256_prefix": v4_sha[:16],
                "capture_mode": ckpt.get("capture_mode", "best_sqi_2.5s_fb_5s"),
            },
            "polarity_guard": {
                "filename": os.path.basename(pg_ckpt_path),
                "sha256_prefix": pg_sha[:16],
                "size_kb": round(os.path.getsize(pg_ckpt_path) / 1024.0, 1),
                "thresholds": {k: round(float(v), 5) for k, v in pg_thrs.items()},
            },
        },
        "sjlife_live_apple_watch_s7_n243": sj_summary,
        "wecgdb_real_ami_wearable": wecg_summary,
        "polarity_guard_zero_shot_validation": pg_summary,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\n[OK] Saved {out_json_path} in {payload['elapsed_seconds']}s", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="weights.v43/asyncwatchnet_v4_3_clinical.pt")
    ap.add_argument("--pg-ckpt", default="weights.v43/asyncwatchnet_polarity_guard.pt")
    ap.add_argument("--cache-dir", default=".cache/wearable_audits")
    ap.add_argument("--out-json", default="artifacts/asyncwatchnet_v4_3_real_wearable_and_polarity_guard_audit.json")
    ap.add_argument("--version-tag", default="v4_3")
    args = ap.parse_args()
    res = run_audit(args.checkpoint, args.pg_ckpt, args.cache_dir, args.out_json, args.version_tag)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
