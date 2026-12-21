"""Tests for MIMIC-IV-ECG WFDB decoding, streaming ingest, ZIP resume/locking, lat3 sidecars, and fold loading."""

from __future__ import annotations

import fcntl
import hashlib
import io
import os
import urllib.error
import zipfile

import numpy as np
import pandas as pd
import pytest

from asyncwatchnet.adapters.cohorts.mimic import ingest as mimic_ingest
from asyncwatchnet.adapters.cohorts.mimic.ingest import (
    MIMIC_ZIP_PREFIX,
    assign_subject_fold,
    decode_mimic_wfdb_5lead_250hz,
    ensure_mimic_iv_ecg_zip,
    extract_sequential_cr2_pair,
    ingest_mimic_iv_ecg_800k,
    load_mimic_fold,
    read_metadata_table,
    write_metadata_table,
)


def _make_wfdb_record_bytes(
    study_id: int,
    lead_signals_mv: dict[str, np.ndarray],
    gain: float = 200.0,
    fs: int = 500,
    inject_lead_off_at: tuple[int, int] | None = None,
) -> tuple[bytes, bytes]:
    """Build realistic MIMIC-IV-ECG `.hea` + `.dat` bytes (`200.0(0)/mV`, swapped `aVF`/`aVL` channel order)."""
    # Match real MIMIC-IV-ECG channel ordering where aVF precedes aVL!
    lead_order = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]
    n_samp = next(iter(lead_signals_mv.values())).shape[0]
    raw_mat = np.zeros((n_samp, 12), dtype="<i2")

    hea_lines = [f"{study_id} 12 {fs} {n_samp} 08:15:00 14/05/2150"]
    for ch_i, lname in enumerate(lead_order):
        mv = lead_signals_mv.get(lname, np.zeros(n_samp, dtype=np.float32))
        adc = np.round(mv * gain).astype(np.int32)
        adc = np.clip(adc, -32700, 32700).astype("<i2")
        raw_mat[:, ch_i] = adc
        hea_lines.append(f"{study_id}.dat 16 {gain:.1f}(0)/mV 16 0 {int(adc[0])} 0 0 {lname}")

    if inject_lead_off_at is not None:
        lo, hi = inject_lead_off_at
        # Inject WFDB format-16 invalid/lead-off sentinel (-32768) on V2 (channel 7)
        raw_mat[lo:hi, 7] = np.int16(-32768)

    hea_bytes = ("\n".join(hea_lines) + "\n").encode("ascii")
    dat_bytes = raw_mat.tobytes(order="C")
    return hea_bytes, dat_bytes


def test_decode_mimic_200mv_gain_swapped_avf_and_leadoff_sentinel() -> None:
    t = np.arange(5000, dtype=np.float32) / 500.0
    sigs = {
        "I": 0.60 * np.sin(2.0 * np.pi * 1.0 * t),
        "III": -0.35 * np.cos(2.0 * np.pi * 1.0 * t),
        "aVF": 9.99 * np.ones_like(t),  # Decoy to prove dynamic name mapping
        "V1": -0.25 * np.ones_like(t),
        "V2": 1.25 * np.ones_like(t),
        "V3": 0.80 * np.ones_like(t),
    }
    sigs["II"] = sigs["I"] + sigs["III"]

    hea_b, dat_b = _make_wfdb_record_bytes(
        40689238,
        sigs,
        gain=200.0,
        fs=500,
        inject_lead_off_at=(1000, 1010),
    )
    arr_fp16, st = decode_mimic_wfdb_5lead_250hz(hea_b, dat_b)

    assert arr_fp16.shape == (5, 2500)
    assert arr_fp16.dtype == np.float16
    assert st["decode_ok"] is True
    assert st["is_full_10s"] is True
    assert st["valid_lead_mask"] == 0b11111
    assert st["has_invalid_samples"] is True
    # Confirm -32768/200 = -163.84 mV spike was cleanly interpolated back to 1.25 mV on V2 (index 3)
    assert np.allclose(arr_fp16[3].astype(np.float32), 1.25, atol=0.01)
    assert np.allclose(arr_fp16[2].astype(np.float32), -0.25, atol=0.01)
    # Confirm 200.0/mV scaling (not 1000.0/mV!) preserved 0.60 mV amplitude on Lead I
    assert abs(float(np.max(arr_fp16[0])) - 0.60) < 0.01


@pytest.fixture
def synthetic_mimic_archive(tmp_path):
    """Build a deterministic 10-patient / 12-record MIMIC-IV-ECG zip spanning train, cal (fold 8), and test (fold 9)."""
    cache_dir = str(tmp_path / "cache")
    packed_dir = str(tmp_path / "packed")
    manifest_dir = str(tmp_path / "artifacts")
    zip_dir = tmp_path / "cache" / "mimic_iv_ecg"
    zip_dir.mkdir(parents=True, exist_ok=True)
    synth_zip = str(zip_dir / "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip")

    fold_to_sid: dict[int, int] = {}
    cand = 10000001
    while len(fold_to_sid) < 10:
        f = assign_subject_fold(cand)
        if f not in fold_to_sid:
            fold_to_sid[f] = cand
        cand += 1

    rec_rows = []
    mm_rows = []
    study_counter = 41000000
    t = np.arange(5000, dtype=np.float32) / 500.0

    with zipfile.ZipFile(synth_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fold_id, sid in sorted(fold_to_sid.items()):
            n_visits = 2 if fold_id in (0, 9) else 1
            for v_i in range(n_visits):
                study_counter += 1
                st_id = study_counter
                ecg_time = f"2150-06-{10 + v_i * 5:02d} 09:30:00"
                rel_path = f"files/p{str(sid)[:4]}/p{sid}/s{st_id}/{st_id}"
                rec_rows.append(
                    {
                        "subject_id": sid,
                        "study_id": st_id,
                        "file_name": str(st_id),
                        "ecg_time": ecg_time,
                        "path": rel_path,
                    }
                )
                if v_i == 0:
                    rep0, rep1 = "Sinus rhythm", "Normal ECG"
                    ste_mv = 0.05
                else:
                    rep0, rep1 = "Sinus tachycardia", "*** ACUTE MI *** | ST elevation, consider acute anterior injury"
                    ste_mv = 0.45

                mm_rows.append(
                    {
                        "subject_id": sid,
                        "study_id": st_id,
                        "cart_id": "CART01",
                        "ecg_time": ecg_time,
                        "report_0": rep0,
                        "report_1": rep1,
                        "rr_interval": 820,
                        "qrs_onset": 100,
                        "qrs_end": 188,
                        "t_end": 410,
                        "qrs_axis": 42,
                        "t_axis": 35,
                    }
                )
                sigs = {
                    "I": 0.50 * np.sin(2.0 * np.pi * 1.2 * t),
                    "III": 0.25 * np.sin(2.0 * np.pi * 1.2 * t),
                    "V1": 0.10 * np.ones_like(t),
                    "V2": ste_mv * np.ones_like(t) + 0.3 * np.sin(2.0 * np.pi * 1.2 * t),
                    "V3": ste_mv * np.ones_like(t),
                }
                hea_b, dat_b = _make_wfdb_record_bytes(
                    st_id,
                    sigs,
                    gain=200.0,
                    inject_lead_off_at=(200, 204) if (fold_id == 9 and v_i == 1) else None,
                )
                zf.writestr(f"{MIMIC_ZIP_PREFIX}/{rel_path}.hea", hea_b)
                zf.writestr(f"{MIMIC_ZIP_PREFIX}/{rel_path}.dat", dat_b)

        rec_buf = io.StringIO()
        pd.DataFrame(rec_rows).to_csv(rec_buf, index=False)
        zf.writestr(f"{MIMIC_ZIP_PREFIX}/record_list.csv", rec_buf.getvalue().encode("utf-8"))

        mm_buf = io.StringIO()
        pd.DataFrame(mm_rows).to_csv(mm_buf, index=False)
        zf.writestr(f"{MIMIC_ZIP_PREFIX}/machine_measurements.csv", mm_buf.getvalue().encode("utf-8"))

    expected_sz = os.path.getsize(synth_zip)
    with open(synth_zip, "rb") as f:
        expected_sha = hashlib.sha256(f.read()).hexdigest()

    return {
        "cache_dir": cache_dir,
        "packed_dir": packed_dir,
        "manifest_dir": manifest_dir,
        "synth_zip": synth_zip,
        "expected_sz": expected_sz,
        "expected_sha": expected_sha,
    }


def test_mimic_zip_cache_reuses_verified_local_archive_without_network(synthetic_mimic_archive) -> None:
    """Existing archive matching size and SHA-256 must be reused with zero network URLs."""
    cfg = synthetic_mimic_archive

    reused = ensure_mimic_iv_ecg_zip(
        cache_dir=cfg["cache_dir"],
        urls=(),
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
        verify_existing_sha256=True,
    )

    assert reused == cfg["synth_zip"]


def test_mimic_ingest_packs_records_and_tracks_longitudinal_visits(synthetic_mimic_archive) -> None:
    """Ingesting a 12-record archive must decode all 5 leads, interpolate lead-off sentinels, and write manifest counts."""
    cfg = synthetic_mimic_archive

    manifest = ingest_mimic_iv_ecg_800k(
        cache_dir=cfg["cache_dir"],
        packed_dir=cfg["packed_dir"],
        manifest_out_dir=cfg["manifest_dir"],
        urls=(),
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
        num_workers=2,
        batch_size=4,
    )

    assert manifest["quality_summary"]["total_records"] == 12
    assert manifest["quality_summary"]["decode_ok_all_5_leads"] == 12
    assert manifest["quality_summary"]["records_with_wfdb_invalid_interpolated"] == 1
    assert manifest["longitudinal_summary"]["total_unique_patients"] == 10
    assert manifest["longitudinal_summary"]["patients_with_2plus_visits"] == 2
    assert manifest["longitudinal_summary"]["patients_new_onset_acute_mi_after_baseline"] == 2
    assert os.path.exists(os.path.join(cfg["manifest_dir"], "mimic_iv_ecg_ingest_manifest.json"))


def test_mimic_ingest_enforces_patient_disjoint_splits_and_fold9_visit_order(synthetic_mimic_archive) -> None:
    """Packed MIMIC folds must keep patients strictly disjoint across train/cal/test and preserve chronological visit indices."""
    cfg = synthetic_mimic_archive
    manifest = ingest_mimic_iv_ecg_800k(
        cache_dir=cfg["cache_dir"],
        packed_dir=cfg["packed_dir"],
        manifest_out_dir=cfg["manifest_dir"],
        urls=(),
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
        num_workers=2,
        batch_size=4,
    )

    full_meta = read_metadata_table(os.path.join(cfg["packed_dir"], manifest["consolidated_metadata_file"]))
    x5_f9, meta_f9 = load_mimic_fold(cfg["packed_dir"], fold=9)

    train_pts = set(full_meta.loc[full_meta["split"] == "train", "subject_id"])
    cal_pts = set(full_meta.loc[full_meta["split"] == "cal", "subject_id"])
    test_pts = set(full_meta.loc[full_meta["split"] == "test", "subject_id"])
    assert len(train_pts) == 8 and len(cal_pts) == 1 and len(test_pts) == 1
    assert not (train_pts & cal_pts) and not (train_pts & test_pts) and not (cal_pts & test_pts)
    assert x5_f9.shape == (2, 5, 2500)
    assert list(meta_f9["visit_idx"]) == [0, 1]
    assert abs(float(meta_f9.iloc[1]["days_since_baseline"]) - 5.0) < 1e-4
    assert int(meta_f9.iloc[1]["prev_study_id"]) == int(meta_f9.iloc[0]["study_id"])
    assert bool(meta_f9.iloc[0]["flag_normal_ecg"]) is True
    assert bool(meta_f9.iloc[1]["flag_acute_mi_stemi"]) is True
    assert bool(meta_f9.iloc[1]["flag_st_elevation"]) is True

    base_cr2, fup_cr2 = extract_sequential_cr2_pair(x5_f9, 0, 1)
    assert base_cr2.shape == (3, 832) and fup_cr2.shape == (3, 832)
    assert float(np.mean(fup_cr2[2]) - np.mean(base_cr2[2])) > 0.30


def test_mimic_ingest_auto_resumes_idempotently_on_second_run(synthetic_mimic_archive) -> None:
    """Re-running MIMIC ingest against already-packed folds must resume idempotently with identical record counts."""
    cfg = synthetic_mimic_archive
    ingest_mimic_iv_ecg_800k(
        cache_dir=cfg["cache_dir"],
        packed_dir=cfg["packed_dir"],
        manifest_out_dir=cfg["manifest_dir"],
        urls=(),
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
        num_workers=2,
        batch_size=4,
    )

    manifest_resumed = ingest_mimic_iv_ecg_800k(
        cache_dir=cfg["cache_dir"],
        packed_dir=cfg["packed_dir"],
        manifest_out_dir=cfg["manifest_dir"],
        urls=(),
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
        num_workers=2,
    )
    assert manifest_resumed["quality_summary"]["total_records"] == 12


def test_mimic_zip_download_guards_part_file_with_exclusive_flock(tmp_path, monkeypatch) -> None:
    """ensure_mimic_iv_ecg_zip must acquire LOCK_EX and release LOCK_UN on `{part_path}.lock` during download."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", b"ok")
    zip_bytes = buf.getvalue()
    expected_sha = hashlib.sha256(zip_bytes).hexdigest()

    class _FakeResp:
        def __init__(self):
            self.status = 200
            self.headers = {"Content-Length": str(len(zip_bytes))}
            self._bio = io.BytesIO(zip_bytes)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    flock_ops: list[int] = []
    real_flock = fcntl.flock

    def _spy_flock(fd: int, op: int) -> None:
        flock_ops.append(op)
        real_flock(fd, op)

    monkeypatch.setattr(mimic_ingest.urllib.request, "urlopen", lambda *_a, **_k: _FakeResp())
    monkeypatch.setattr(mimic_ingest.fcntl, "flock", _spy_flock)

    target = str(tmp_path / "mimic.zip")
    out = ensure_mimic_iv_ecg_zip(
        cache_dir=str(tmp_path),
        zip_path=target,
        urls=("https://example.invalid/mimic.zip",),
        expected_bytes=len(zip_bytes),
        expected_sha256=expected_sha,
    )

    assert out == target
    assert os.path.exists(target)
    assert os.path.exists(f"{target}.part.lock")
    assert flock_ops == [fcntl.LOCK_EX, fcntl.LOCK_UN]


def test_mimic_ingest_crash_mid_overwrite_invalidates_stale_metadata_and_forces_repack(
    synthetic_mimic_archive, monkeypatch
) -> None:
    """A crash between committing `fold_k.npy` and writing `fold_k_meta.parquet` must never pair stale metadata."""
    cfg = synthetic_mimic_archive
    ingest_mimic_iv_ecg_800k(
        cache_dir=cfg["cache_dir"],
        packed_dir=cfg["packed_dir"],
        manifest_out_dir=cfg["manifest_dir"],
        urls=(),
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
        num_workers=2,
        batch_size=4,
    )
    marker_f0 = os.path.join(cfg["packed_dir"], ".fold_0.complete")
    meta_f0_pq = os.path.join(cfg["packed_dir"], "fold_0_meta.parquet")
    meta_f0_csv = os.path.join(cfg["packed_dir"], "fold_0_meta.csv.gz")
    assert os.path.exists(marker_f0) and (os.path.exists(meta_f0_pq) or os.path.exists(meta_f0_csv))

    real_write_meta = mimic_ingest.write_metadata_table

    def _crash_on_fold0_meta(df: pd.DataFrame, target_path: str) -> str:
        if os.path.basename(target_path) == "fold_0_meta.parquet":
            raise RuntimeError("simulated crash after fold_0.npy commit")
        return real_write_meta(df, target_path)

    monkeypatch.setattr(mimic_ingest, "write_metadata_table", _crash_on_fold0_meta)
    with pytest.raises(RuntimeError, match=r"simulated crash after fold_0\.npy commit"):
        ingest_mimic_iv_ecg_800k(
            cache_dir=cfg["cache_dir"],
            packed_dir=cfg["packed_dir"],
            manifest_out_dir=cfg["manifest_dir"],
            urls=(),
            expected_bytes=cfg["expected_sz"],
            expected_sha256=cfg["expected_sha"],
            num_workers=2,
            batch_size=4,
            overwrite=True,
        )

    # Stale metadata and completion marker were invalidated BEFORE fold_0.npy was committed
    assert not os.path.exists(marker_f0)
    assert not os.path.exists(meta_f0_pq) and not os.path.exists(meta_f0_csv)

    # Subsequent resume run (`overwrite=False`) detects missing completion marker and repacks fold 0 cleanly
    monkeypatch.setattr(mimic_ingest, "write_metadata_table", real_write_meta)
    manifest = ingest_mimic_iv_ecg_800k(
        cache_dir=cfg["cache_dir"],
        packed_dir=cfg["packed_dir"],
        manifest_out_dir=cfg["manifest_dir"],
        urls=(),
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
        num_workers=2,
        batch_size=4,
        overwrite=False,
    )
    assert manifest["quality_summary"]["total_records"] == 12
    assert os.path.exists(marker_f0) and (os.path.exists(meta_f0_pq) or os.path.exists(meta_f0_csv))


def test_mimic_zip_finalize_writes_sha256_sidecar_after_atomic_replace(tmp_path, monkeypatch) -> None:
    """_finalize_downloaded_mimic_part must atomically replace target_zip BEFORE writing the `.sha256` sidecar."""
    part_path = str(tmp_path / "mimic.zip.part")
    target_zip = str(tmp_path / "mimic.zip")
    payload = b"synthetic-zip-payload"
    with open(part_path, "wb") as fh:
        fh.write(payload)
    digest = hashlib.sha256(payload).hexdigest()

    order: list[str] = []
    real_replace = os.replace
    real_write_sidecar = mimic_ingest._write_sha256_sidecar

    def _spy_replace(src, dst):
        if src == part_path and dst == target_zip:
            order.append("replace")
        return real_replace(src, dst)

    def _spy_sidecar(zpath, sha):
        order.append("sidecar")
        return real_write_sidecar(zpath, sha)

    monkeypatch.setattr(mimic_ingest.os, "replace", _spy_replace)
    monkeypatch.setattr(mimic_ingest, "_write_sha256_sidecar", _spy_sidecar)

    out = mimic_ingest._finalize_downloaded_mimic_part(
        part_path,
        target_zip,
        expected_sha256=digest,
        inline_digest=digest,
        mirror_host="example.invalid",
        on_persisted=None,
    )
    assert out == target_zip
    assert order == ["replace", "sidecar"]
    assert os.path.exists(f"{target_zip}.sha256")


def test_mimic_zip_download_recovers_from_http_416_by_removing_stale_part(tmp_path, monkeypatch) -> None:
    """HTTP 416 (Range Not Satisfiable) must remove stale `.part` and retry cleanly from byte 0."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", b"ok")
    zip_bytes = buf.getvalue()
    expected_sha = hashlib.sha256(zip_bytes).hexdigest()

    target = str(tmp_path / "mimic.zip")
    stale_part = f"{target}.part"
    with open(stale_part, "wb") as fh:
        fh.write(b"stale-partial-bytes")

    seen_range_headers: list[str | None] = []

    class _FakeResp:
        def __init__(self):
            self.status = 200
            self.headers = {"Content-Length": str(len(zip_bytes))}
            self._bio = io.BytesIO(zip_bytes)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_urlopen(req, **_k):
        rng = req.get_header("Range")
        seen_range_headers.append(rng)
        if rng is not None:
            raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)
        return _FakeResp()

    monkeypatch.setattr(mimic_ingest.urllib.request, "urlopen", _fake_urlopen)

    out = ensure_mimic_iv_ecg_zip(
        cache_dir=str(tmp_path),
        zip_path=target,
        urls=("https://example.invalid/mimic.zip",),
        expected_bytes=len(zip_bytes),
        expected_sha256=expected_sha,
    )
    assert out == target
    assert seen_range_headers == [f"bytes={len(b'stale-partial-bytes')}-", None]
    assert os.path.exists(target) and os.path.exists(f"{target}.sha256")


def test_mimic_lat3_marker_resume_and_invalidation_on_5lead_overwrite(synthetic_mimic_archive, monkeypatch) -> None:
    """pack_mimic_lat3_sidecars writes/verifies `.fold_k_lat3.complete`, and 5-lead overwrite invalidates stale lat3 files."""
    cfg = synthetic_mimic_archive
    ingest_mimic_iv_ecg_800k(
        cache_dir=cfg["cache_dir"],
        packed_dir=cfg["packed_dir"],
        manifest_out_dir=cfg["manifest_dir"],
        urls=(),
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
        num_workers=2,
        batch_size=4,
    )

    res1 = mimic_ingest.pack_mimic_lat3_sidecars(
        cache_dir=cfg["cache_dir"],
        packed_dir=cfg["packed_dir"],
        folds=(0,),
        num_workers=2,
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
    )
    lat_f0 = os.path.join(cfg["packed_dir"], "fold_0_lat3.npy")
    lat_marker_f0 = os.path.join(cfg["packed_dir"], ".fold_0_lat3.complete")
    assert len(res1["packed_folds"]) == 1
    assert os.path.exists(lat_f0) and os.path.exists(lat_marker_f0)

    # Second run resumes cleanly via `.fold_0_lat3.complete`
    res2 = mimic_ingest.pack_mimic_lat3_sidecars(
        cache_dir=cfg["cache_dir"],
        packed_dir=cfg["packed_dir"],
        folds=(0,),
        num_workers=2,
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
    )
    assert res2["packed_folds"] == [] and res2["already_present_folds"] == [0]

    # Removing `.fold_0_lat3.complete` forces repack on resume
    os.remove(lat_marker_f0)
    res3 = mimic_ingest.pack_mimic_lat3_sidecars(
        cache_dir=cfg["cache_dir"],
        packed_dir=cfg["packed_dir"],
        folds=(0,),
        num_workers=2,
        expected_bytes=cfg["expected_sz"],
        expected_sha256=cfg["expected_sha"],
    )
    assert len(res3["packed_folds"]) == 1 and os.path.exists(lat_marker_f0)

    # Overwriting fold 0 during 5-lead ingest must invalidate stale `fold_0_lat3.npy` and `.fold_0_lat3.complete`
    real_write_meta = mimic_ingest.write_metadata_table

    def _crash_fold0(df: pd.DataFrame, target_path: str) -> str:
        if os.path.basename(target_path) == "fold_0_meta.parquet":
            raise RuntimeError("crash after fold_0.npy commit")
        return real_write_meta(df, target_path)

    monkeypatch.setattr(mimic_ingest, "write_metadata_table", _crash_fold0)
    with pytest.raises(RuntimeError, match=r"crash after fold_0\.npy commit"):
        ingest_mimic_iv_ecg_800k(
            cache_dir=cfg["cache_dir"],
            packed_dir=cfg["packed_dir"],
            manifest_out_dir=cfg["manifest_dir"],
            urls=(),
            expected_bytes=cfg["expected_sz"],
            expected_sha256=cfg["expected_sha"],
            num_workers=2,
            batch_size=4,
            overwrite=True,
        )
    assert not os.path.exists(lat_f0)
    assert not os.path.exists(lat_marker_f0)


def test_load_mimic_fold_rejects_half_committed_folds_and_supports_premarker_fixtures(tmp_path) -> None:
    """load_mimic_fold must fail on missing `.fold_k.complete` when markers/staging exist, while allowing pre-marker fixtures."""
    packed = tmp_path / "packed"
    packed.mkdir()
    np.save(packed / "fold_0.npy", np.zeros((2, 5, 2500), dtype=np.float16))
    write_metadata_table(pd.DataFrame({"subject_id": [1, 2], "study_id": [10, 20]}), str(packed / "fold_0_meta.parquet"))

    # Pre-marker fixture (no `.fold_*.complete` and no staging files) loads cleanly
    x5, meta = load_mimic_fold(str(packed), fold=0)
    assert x5.shape == (2, 5, 2500) and len(meta) == 2

    # Marker-aware directory (`.fold_1.complete` present, `.fold_0.complete` missing) fails loudly
    (packed / ".fold_1.complete").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="incomplete or half-committed"):
        load_mimic_fold(str(packed), fold=0)

    # Staging file present without `.fold_0.complete` also fails loudly
    (packed / ".fold_1.complete").unlink()
    (packed / ".fold_0.staging.99999.npy").write_bytes(b"partial")
    with pytest.raises(RuntimeError, match="incomplete or half-committed"):
        load_mimic_fold(str(packed), fold=0)
