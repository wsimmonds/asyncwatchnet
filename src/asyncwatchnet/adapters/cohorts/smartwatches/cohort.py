"""Commercial smartwatch benchmark (PhysioNet g59m-vn30) adapter: download, WFDB Bode TF estimation, and caching."""

from __future__ import annotations

import concurrent.futures
import glob
import itertools
import math
import os
import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.signal import resample_poly, welch

from ....app.runtime import ProgressBar
from ....core.signal.dsp import FS
from ..shared import _fetch_to_file, is_remote_fuse_path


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
            fs_int = round(fs_in)
            g = math.gcd(target_fs, fs_int)
            sig = resample_poly(sig, target_fs // g, fs_int // g)
        return sig - np.mean(sig), fs_in
    except (OSError, ValueError, IndexError, TypeError):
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
            for b0, b1 in itertools.pairwise(edges):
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


SMARTWATCH_URLS = (
    "https://physionet-open.s3.amazonaws.com/ecg-capable-smartwatches/1.0.1",
    "https://physionet.org/files/ecg-capable-smartwatches/1.0.1",
)


def ensure_smartwatch_benchmark(cache_dir: str) -> str:
    """Ensure PhysioNet 10.13026/g59m-vn30 METRON PS-440 smartwatch benchmark records exist locally."""
    sw_root = os.path.join(cache_dir, "smartwatch_raw")
    os.makedirs(sw_root, exist_ok=True)
    rec_file = os.path.join(sw_root, "RECORDS")
    if not os.path.exists(rec_file):
        _fetch_to_file(rec_file, "RECORDS", SMARTWATCH_URLS)

    with open(rec_file) as f:
        records = [ln.strip() for ln in f if ln.strip()]

    keep_prefixes = ("philips_tc30/", "applewatch_serie9/", "samsunggalaxy6/", "fitbitsense2/", "withingsscanwatch/")
    selected = [r for r in records if r.startswith(keep_prefixes)]
    missing_files = [r + ext for r in selected for ext in (".hea", ".dat") if not os.path.exists(os.path.join(sw_root, r + ext))]
    if missing_files:
        with ProgressBar(total=len(missing_files), desc="Download Smartwatch Bench (g59m-vn30)", unit="files") as pbar:

            def _worker(rel: str) -> None:
                nb = _fetch_to_file(os.path.join(sw_root, rel), rel, SMARTWATCH_URLS)
                pbar.update(1, n_bytes=nb)

            with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
                futures = [ex.submit(_worker, rel) for rel in missing_files]
                for fut in concurrent.futures.as_completed(futures):
                    fut.result()
    return sw_root


WATCH_DISPLAY_NAMES: Dict[str, str] = {
    "applewatch_serie9": "Apple Watch S9",
    "samsunggalaxy6": "Samsung Galaxy W6",
    "fitbitsense2": "Fitbit Sense 2",
    "withingsscanwatch": "Withings ScanWatch",
}


def ensure_smartwatch_bode_tfs_cached(cache_dir: str) -> Dict[str, Dict[str, Any]]:
    """Compute (or reload cached) paired smartwatch Bode transfer functions from PhysioNet `g59m-vn30`."""
    npz_path = os.path.join(cache_dir, "smartwatch_bode_tfs_250hz.npz")
    if os.path.exists(npz_path):
        d = np.load(npz_path, allow_pickle=True)
        out: Dict[str, Dict[str, Any]] = {}
        for slug in WATCH_DISPLAY_NAMES:
            if f"{slug}__f_2048" in d.files:
                out[slug] = {
                    "f_2048": d[f"{slug}__f_2048"],
                    "h_2048_paired_bode": d[f"{slug}__h_2048_paired_bode"],
                    "bode_gain_045_085hz": float(d[f"{slug}__gain045"][0]),
                }
        if len(out) == len(WATCH_DISPLAY_NAMES):
            return out

    sw_cache = "/tmp/asyncwatchnet_sw_cache" if is_remote_fuse_path(cache_dir) else cache_dir
    sw_root = ensure_smartwatch_benchmark(sw_cache)
    raw_tfs = estimate_smartwatch_transfer_functions(sw_root)
    save_dict: Dict[str, Any] = {}
    out = {}
    for slug in WATCH_DISPLAY_NAMES:
        rec = raw_tfs[slug]
        save_dict[f"{slug}__f_2048"] = rec["f_2048"]
        save_dict[f"{slug}__h_2048_paired_bode"] = rec["h_2048_paired_bode"]
        save_dict[f"{slug}__gain045"] = np.array([rec["bode_gain_045_085hz"]], dtype=np.float64)
        out[slug] = {
            "f_2048": rec["f_2048"],
            "h_2048_paired_bode": rec["h_2048_paired_bode"],
            "bode_gain_045_085hz": float(rec["bode_gain_045_085hz"]),
        }
    os.makedirs(cache_dir, exist_ok=True)
    tmp_p = f"{npz_path[:-4]}.part.{os.getpid()}.npz"
    np.savez_compressed(tmp_p, **save_dict)
    os.replace(tmp_p, npz_path)
    return out
