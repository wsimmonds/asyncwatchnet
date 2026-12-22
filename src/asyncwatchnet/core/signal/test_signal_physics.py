"""Lifecycle Stage 1: Watch acquisition, bipolar geometry, beat/QT physics, and AFE harmonization."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.signal import butter, lfilter

from asyncwatchnet.app.training.augmentation import (
    augment_base_batch_on_device,
    augment_clinical_batch_on_device,
)
from asyncwatchnet.core.signal._synth_ecg import (
    _pack_bipolar_4lead,
    _synth_periodic_4lead_strip,
    _synth_periodic_lead,
    _synth_single_beat,
)
from asyncwatchnet.core.signal.beats import (
    BEAT_ANCHOR,
    BEAT_LEN,
    compute_adaptive_isoelectric_baseline_gpu,
    extract_base_beats_and_features_gpu,
)
from asyncwatchnet.core.signal.dsp import (
    FS,
    FULL_LEN,
    SEG_LEN,
    SEG_LEN_4LEAD,
    apply_inter_lead_physiological_drift,
    apply_transfer_function,
    beat_consistency_sqi_3seg,
    compute_strip_sqis,
    derive_bipolar_8lead_chest,
    derive_bipolar_chest_leads,
    inject_controlled_interlead_hr_shift,
    reconstruct_simultaneous_12lead_from_bip8,
    slice_sequential_windows,
)
from asyncwatchnet.core.signal.filters import (
    TRUNK_LPF_CUTOFF_HZ,
    WATCH_RAIL_MAX_MV,
    WATCH_RAIL_MIN_MV,
    apply_complex_transfer_function,
    apply_linear_phase_fir_gpu,
    build_aug_lpf_kernel_bank,
    build_causal_iir_kernel_bank,
    build_linear_phase_lpf_kernel,
    harmonize_cross_afe_waveforms,
    reconstruct_minimum_phase_tf,
)


def test_bipolar_cr2_minus_cl2_equals_lead_i():
    """Physical consistency: CR2 (chest - RA) minus CL2 (chest - LA) must identically equal Lead I (LA - RA)."""
    rng = np.random.default_rng(7)
    x5 = rng.normal(0.0, 0.5, size=(8, 5, 2500)).astype(np.float32)
    bipolar = derive_bipolar_chest_leads(x5)
    lead_i = bipolar[:, 0, :]
    cr2 = bipolar[:, 3, :]
    cl2 = bipolar[:, 5, :]
    np.testing.assert_allclose(cr2 - cl2, lead_i, rtol=1e-5, atol=1e-5)


def test_disjoint_sequential_slicing():
    """Sequential windows must sample strictly non-overlapping [0:832], [832:1664], [1664:2496] intervals."""
    x3 = np.zeros((2, 3, 2500), dtype=np.float32)
    x3[:, 0, 0:SEG_LEN] = 1.0
    x3[:, 1, SEG_LEN : 2 * SEG_LEN] = 2.0
    x3[:, 2, 2 * SEG_LEN : 3 * SEG_LEN] = 3.0
    sliced = slice_sequential_windows(x3)
    assert sliced.shape == (2, 3, SEG_LEN)
    assert np.all(sliced[:, 0, :] == 1.0)
    assert np.all(sliced[:, 1, :] == 2.0)
    assert np.all(sliced[:, 2, :] == 3.0)


def test_beat_consistency_sqi_bounds():
    """Flatlines (<2 cardiac cycles) must yield SQI == 0.0; clean periodic QRS trains must exceed SQI > 0.90."""
    flat = np.zeros(SEG_LEN, dtype=np.float32)
    assert beat_consistency_sqi_3seg(flat) == 0.0

    t = np.arange(SEG_LEN, dtype=np.float32) / float(FS)
    synth_ecg = np.zeros_like(t)
    for beat_t in (0.6, 1.4, 2.2, 3.0):
        synth_ecg += 1.2 * np.exp(-0.5 * ((t - beat_t) / 0.018) ** 2) + 0.25 * np.exp(-0.5 * ((t - (beat_t + 0.22)) / 0.055) ** 2)
    sqi_single = beat_consistency_sqi_3seg(synth_ecg)
    assert sqi_single > 0.92

    strip = np.stack([synth_ecg, synth_ecg, flat], axis=0)[None, :, :]
    assert compute_strip_sqis(strip, agg="min")[0] == 0.0
    assert 0.60 < compute_strip_sqis(strip, agg="mean")[0] < 0.70


class TestBeatWindowAndQTIntegrity:
    """Invariant:
      Any beat-templating implementation MUST span enough post-QRS duration (`>= 550 ms`) to represent full resting
      and prolonged T-waves without right-edge clipping, while still preserving clean single beats during athlete
      bradycardia (`48 bpm`) inside a `2.50 s` (`624`-sample) 4-scan capture window.
    """

    def test_normal_resting_60bpm_t_wave_fully_captured_without_truncation(self):
        # 60 bpm -> RR = 1000 ms; normal QT = 420 ms (T-peak ~330 ms, T-end ~420 ms post-onset)
        li = _synth_periodic_lead(SEG_LEN, hr_bpm=60.0, t_peak_ms=330.0, t_sigma_ms=38.0, t_amp_mv=0.45)
        l3 = _synth_periodic_lead(SEG_LEN, hr_bpm=60.0, t_peak_ms=330.0, t_sigma_ms=38.0, t_amp_mv=0.35)
        v2 = _synth_periodic_lead(SEG_LEN, hr_bpm=60.0, t_peak_ms=330.0, t_sigma_ms=38.0, t_amp_mv=0.55)
        v4 = _synth_periodic_lead(SEG_LEN, hr_bpm=60.0, t_peak_ms=330.0, t_sigma_ms=38.0, t_amp_mv=0.50)
        x4 = _pack_bipolar_4lead(li, l3, v2, v4)

        beats_10, lsqi, _ = extract_base_beats_and_features_gpu(x4, has_lead4=torch.tensor([1.0]))
        post_onset_ms = (beats_10.shape[-1] - BEAT_ANCHOR) * (1000.0 / FS)
        assert post_onset_ms >= 550.0, f"Post-onset window ({post_onset_ms} ms) still truncates resting/prolonged QT!"
        assert float(lsqi.min()) > 0.80

        # T-wave peak around +330 ms (~anchor + 82) MUST be captured well inside the template, and return near 0 by +480 ms
        b_v2 = beats_10[0, 6].numpy()
        t_window = b_v2[BEAT_ANCHOR + 60 : BEAT_ANCHOR + 105]  # +240..+420 ms
        tail_window = b_v2[BEAT_ANCHOR + 120 : BEAT_ANCHOR + 140]  # +480..+560 ms
        assert float(t_window.max()) > 0.35, "T-wave apex at +330 ms was missed or truncated!"
        assert abs(float(tail_window.mean())) < 0.08, "Terminal T-wave did not return to baseline inside window!"

    def test_prolonged_qt_500ms_at_55bpm_preserved_without_right_edge_clipping(self):
        # Prolonged QT = 500 ms (T-peak at +410 ms, T-end at +500 ms post-onset)
        li = _synth_periodic_lead(SEG_LEN, hr_bpm=55.0, t_peak_ms=410.0, t_sigma_ms=40.0, t_amp_mv=0.40)
        l3 = _synth_periodic_lead(SEG_LEN, hr_bpm=55.0, t_peak_ms=410.0, t_sigma_ms=40.0, t_amp_mv=0.30)
        v2 = _synth_periodic_lead(SEG_LEN, hr_bpm=55.0, t_peak_ms=410.0, t_sigma_ms=40.0, t_amp_mv=0.50)
        v4 = _synth_periodic_lead(SEG_LEN, hr_bpm=55.0, t_peak_ms=410.0, t_sigma_ms=40.0, t_amp_mv=0.45)
        x4 = _pack_bipolar_4lead(li, l3, v2, v4)

        beats_10, _lsqi, _ = extract_base_beats_and_features_gpu(x4, has_lead4=torch.tensor([1.0]))
        b_v2 = beats_10[0, 6].numpy()
        # Late T-wave apex at +410 ms (~anchor + 102) MUST be strictly interior (not on the last sample!)
        late_t_region = b_v2[BEAT_ANCHOR + 85 : BEAT_ANCHOR + 125]  # +340..+500 ms
        peak_local_idx = int(np.argmax(late_t_region))
        assert float(late_t_region[peak_local_idx]) > 0.30, "Prolonged T-wave apex (+410 ms) was lost!"
        assert 5 <= peak_local_idx <= len(late_t_region) - 5, "Prolonged T-wave apex hit window boundary!"
        assert abs(float(b_v2[-1])) < 0.12, "Right edge of beat template still cuts through prolonged T-wave!"

    def test_athlete_bradycardia_48bpm_single_beat_survives_in_4scan_window(self):
        # 48 bpm (RR = 1250 ms) in 2.50 s (`624`-sample) 4-scan capture -> 1-2 beats; must NOT zero out!
        li = _synth_periodic_lead(SEG_LEN_4LEAD, hr_bpm=48.0, phase_ms=420.0, r_amp_mv=1.4, t_peak_ms=340.0, t_amp_mv=0.45)
        l3 = _synth_periodic_lead(SEG_LEN_4LEAD, hr_bpm=48.0, phase_ms=460.0, r_amp_mv=1.1, t_peak_ms=340.0, t_amp_mv=0.35)
        v2 = _synth_periodic_lead(SEG_LEN_4LEAD, hr_bpm=48.0, phase_ms=500.0, r_amp_mv=1.3, t_peak_ms=340.0, t_amp_mv=0.50)
        v4 = _synth_periodic_lead(SEG_LEN_4LEAD, hr_bpm=48.0, phase_ms=540.0, r_amp_mv=1.5, t_peak_ms=340.0, t_amp_mv=0.55)
        x4 = _pack_bipolar_4lead(li, l3, v2, v4)

        beats_10, lsqi, _ = extract_base_beats_and_features_gpu(x4, has_lead4=torch.tensor([1.0]))
        assert float(lsqi.min()) >= 0.36, f"Bradycardia single-beat extraction collapsed SQI: {lsqi}"
        assert float(beats_10[0, 6].abs().max()) > 0.5, "Bradycardia Virtual V2 template was zeroed out!"


class TestQRSOnsetAlignmentAndWCTSuperposition:
    """Invariant:
      Sequential-lead alignment prior to WCT subtraction MUST align leads to a shared depolarization start (QRS onset
      or phase-consistent reference) so that a `+24 ms` inter-lead peak-latency skew with `0.0 mV` true ST elevation
      does NOT create phantom ST-segment shift in `Virtual V2`, while preserving true focal ST elevation and raw `CR2`
      limb-noise fail-safety.
    """

    def test_lbbb_24ms_peak_latency_skew_does_not_inject_phantom_st_in_virtual_v2(self):
        # True dipole at identical QRS onset (t=0 ms), with ZERO true ST elevation in V2:
        #   - Lead I peaks EARLY (+20 ms after QRS onset, wide QRS)
        #   - Lead III peaks moderately (+28 ms)
        #   - True unipolar V2 is small/early, while CR2 = V2 + WCT peaks LATE (+44 ms -> +24 ms intrinsicoid skew vs Lead I!)
        # Give each channel a DIFFERENT asynchronous start phase (simulating sequential watch scans!)
        t_len = SEG_LEN
        li_sync = _synth_periodic_lead(t_len, hr_bpm=72.0, phase_ms=300.0, qrs_peak_ms=20.0, qrs_sigma_ms=14.0, r_amp_mv=1.6, s_amp_mv=0.2, st_elev_mv=0.0, t_amp_mv=0.25)
        l3_sync = _synth_periodic_lead(t_len, hr_bpm=72.0, phase_ms=300.0, qrs_peak_ms=28.0, qrs_sigma_ms=16.0, r_amp_mv=0.9, s_amp_mv=0.3, st_elev_mv=0.0, t_amp_mv=0.20)
        # True V2 has NO ST elevation (`st_elev_mv=0.0`), but a delayed intrinsicoid deflection peaking at +44 ms (+24 ms after Lead I!)
        v2_sync = _synth_periodic_lead(t_len, hr_bpm=72.0, phase_ms=300.0, qrs_peak_ms=44.0, qrs_sigma_ms=16.0, r_amp_mv=1.4, s_amp_mv=0.3, st_elev_mv=0.0, t_amp_mv=0.25)
        v4_sync = _synth_periodic_lead(t_len, hr_bpm=72.0, phase_ms=300.0, qrs_peak_ms=44.0, qrs_sigma_ms=16.0, r_amp_mv=1.2, s_amp_mv=0.2, st_elev_mv=0.0, t_amp_mv=0.25)
        wct_sync = (2.0 * li_sync + l3_sync) / 3.0
        cr2_sync = v2_sync + wct_sync
        cr4_sync = v4_sync + wct_sync

        # Desynchronize the 4 sequential scans by arbitrary circular shifts (17, 53, 89 samples!)
        x4 = torch.from_numpy(
            np.stack(
                [
                    np.roll(li_sync, 0),
                    np.roll(l3_sync, 17),
                    np.roll(cr2_sync, 53),
                    np.roll(cr4_sync, 89),
                ],
                axis=0,
            )[None, :, :].astype(np.float32)
        )

        beats_10, _, _ = extract_base_beats_and_features_gpu(x4, has_lead4=torch.tensor([1.0]))
        b_v2 = beats_10[0, 6].numpy()
        # ST-segment region (+110 .. +170 ms post QRS onset, well past the 100 ms wide QRS) must stay near 0.0 mV!
        st_region_v2 = b_v2[BEAT_ANCHOR + 28 : BEAT_ANCHOR + 44]
        assert abs(float(st_region_v2.mean())) < 0.06, (
            f"LBBB +24 ms peak skew injected phantom ST shift in Virtual V2: {float(st_region_v2.mean()):+.4f} mV!"
        )

    def test_m_notched_lbbb_qrs_does_not_misalign_onset_anchor(self):
        # M-shaped R-R' LBBB (peaks at +20 ms and +58 ms with brief mid-QRS notch)
        li = _synth_periodic_lead(SEG_LEN, hr_bpm=70.0, phase_ms=320.0, qrs_peak_ms=20.0, m_notch_ms=58.0, qrs_sigma_ms=11.0, r_amp_mv=1.2, st_elev_mv=0.0)
        l3 = _synth_periodic_lead(SEG_LEN, hr_bpm=70.0, phase_ms=360.0, qrs_peak_ms=22.0, m_notch_ms=60.0, qrs_sigma_ms=11.0, r_amp_mv=0.8, st_elev_mv=0.0)
        v2 = _synth_periodic_lead(SEG_LEN, hr_bpm=70.0, phase_ms=400.0, qrs_peak_ms=24.0, m_notch_ms=62.0, qrs_sigma_ms=11.0, r_amp_mv=1.0, st_elev_mv=0.0)
        v4 = _synth_periodic_lead(SEG_LEN, hr_bpm=70.0, phase_ms=440.0, qrs_peak_ms=24.0, m_notch_ms=62.0, qrs_sigma_ms=11.0, r_amp_mv=1.0, st_elev_mv=0.0)
        x4 = _pack_bipolar_4lead(li, l3, v2, v4)

        beats_10, _, _ = extract_base_beats_and_features_gpu(x4, has_lead4=torch.tensor([1.0]))
        b_i = beats_10[0, 0].numpy()
        # Both M-peaks (+20 ms and +58 ms) must sit AFTER BEAT_ANCHOR (the QRS onset), NOT before!
        pre_onset_energy = float(np.abs(b_i[BEAT_ANCHOR - 10 : BEAT_ANCHOR - 2]).max())
        post_onset_peak = float(np.abs(b_i[BEAT_ANCHOR : BEAT_ANCHOR + 30]).max())
        assert pre_onset_energy < 0.25 * post_onset_peak, (
            f"M-notched LBBB misaligned onset into QRS body (pre={pre_onset_energy:.3f}, post={post_onset_peak:.3f})!"
        )

    def test_true_anterior_stemi_preserved_and_raw_cr2_failsafe_survives_dead_limb(self):
        # True +0.30 mV focal anterior STEMI in V2; verify Virtual V2 recovers positive STE AND Raw CR2 survives if Lead I flatlines!
        li = _synth_periodic_lead(SEG_LEN, hr_bpm=75.0, phase_ms=300.0, st_elev_mv=0.0)
        l3 = _synth_periodic_lead(SEG_LEN, hr_bpm=75.0, phase_ms=340.0, st_elev_mv=-0.10)
        v2 = _synth_periodic_lead(SEG_LEN, hr_bpm=75.0, phase_ms=380.0, st_elev_mv=0.30)
        v4 = _synth_periodic_lead(SEG_LEN, hr_bpm=75.0, phase_ms=420.0, st_elev_mv=0.20)
        x4 = _pack_bipolar_4lead(li, l3, v2, v4)

        beats_10, _, _ = extract_base_beats_and_features_gpu(x4, has_lead4=torch.tensor([1.0]))
        st_v2 = float(beats_10[0, 6, BEAT_ANCHOR + 22 : BEAT_ANCHOR + 38].mean())
        assert st_v2 > 0.18, f"True +0.30 mV anterior STEMI lost in Virtual V2 (got {st_v2:+.3f} mV)"

        # Now flatline Lead I (limb motion dropout): Virtual V2 zeros out cleanly, but Raw CR2 (channel 8) stays intact!
        x4_bad_limb = x4.clone()
        x4_bad_limb[:, 0, :] = 0.0
        beats_fail, _, _ = extract_base_beats_and_features_gpu(x4_bad_limb, has_lead4=torch.tensor([1.0]))
        assert float(beats_fail[0, 6].abs().max()) == 0.0, "Virtual V2 should mask cleanly when Lead I is dead"
        assert float(beats_fail[0, 8].abs().max()) > 0.50, "Raw CR2 fail-safe channel must remain active when limb drops!"


class TestAdaptiveIsoelectricBaseline:
    """Invariant:
      Isoelectric referencing MUST stay strictly outside the QRS complex even for wide QRS (`>= 140 ms`), and MUST
      fall back to a quiet diastolic TP plateau whenever PR is shifted (pericarditis PR depression) or noisy (AFib),
      while still exposing `PR - TP` (Spodick sign) as an informative feature.
    """

    def test_wide_qrs_160ms_baseline_never_samples_inside_qrs(self):
        t_rel = (np.arange(BEAT_LEN) - BEAT_ANCHOR) * (1000.0 / FS)
        # Wide 160 ms QRS with constant +0.25 mV DC offset across the whole beat (true ST = 0.0 mV above TP!)
        beat = _synth_single_beat(t_rel, qrs_peak_ms=40.0, m_notch_ms=95.0, qrs_sigma_ms=20.0, r_amp_mv=1.4, st_elev_mv=0.0) + 0.25
        beats_t = torch.from_numpy(beat.astype(np.float32)).view(1, 1, BEAT_LEN)
        iso, _, used_tp = compute_adaptive_isoelectric_baseline_gpu(beats_t, torch.tensor([0.85]))
        assert abs(float(iso[0, 0, 0]) - 0.25) < 0.03, f"Wide-QRS baseline drifted from true +0.25 mV DC: {float(iso[0,0,0]):.4f}"
        assert float(used_tp[0, 0]) == 1.0, "Wide QRS (>= 120 ms) should engage diastolic TP-plateau fallback!"

    def test_pericarditis_pr_depression_uses_tp_plateau_and_preserves_spodick_sign(self):
        t_rel = (np.arange(BEAT_LEN) - BEAT_ANCHOR) * (1000.0 / FS)
        # Acute pericarditis: TP is 0.00 mV, PR is depressed by -0.12 mV, true ST elevation above TP is +0.10 mV
        beat = _synth_single_beat(t_rel, st_elev_mv=0.10, pr_dep_mv=-0.12)
        beats_t = torch.from_numpy(beat.astype(np.float32)).view(1, 1, BEAT_LEN)
        iso, pr_minus_tp, used_tp = compute_adaptive_isoelectric_baseline_gpu(beats_t, torch.tensor([0.85]))
        # Must select TP (~0.00 mV), NOT the depressed PR (-0.12 mV), so ST is not inflated from +0.10 to +0.22 mV!
        assert abs(float(iso[0, 0, 0])) < 0.03, f"Pericarditis PR depression corrupted baseline: {float(iso[0,0,0]):+.4f} mV"
        assert float(used_tp[0, 0]) == 1.0, "PR depression > 0.04 mV must trigger TP-plateau fallback!"
        assert float(pr_minus_tp[0, 0]) < -0.06, f"Spodick PR-minus-TP cue was lost: {float(pr_minus_tp[0,0]):+.4f} mV"

    def test_afib_chaotic_f_waves_on_pr_trigger_quiet_tp_fallback(self):
        t_rel = (np.arange(BEAT_LEN) - BEAT_ANCHOR) * (1000.0 / FS)
        rng = np.random.default_rng(42)
        beat = _synth_single_beat(t_rel, st_elev_mv=0.0)
        # Inject chaotic f-waves strictly over PR segment [-40 .. -8 ms] while TP remains quiet
        beat[BEAT_ANCHOR - 10 : BEAT_ANCHOR - 2] += rng.normal(0.0, 0.08, size=8)
        beats_t = torch.from_numpy(beat.astype(np.float32)).view(1, 1, BEAT_LEN)
        iso, _, used_tp = compute_adaptive_isoelectric_baseline_gpu(beats_t, torch.tensor([0.85]))
        assert float(used_tp[0, 0]) == 1.0, "Noisy AFib PR segment failed to fall back to quiet TP plateau!"
        assert abs(float(iso[0, 0, 0])) < 0.03


class TestCausalWatchPhaseAndAFEHarmonization:
    """Invariant:
      1. Minimum-phase complex TF reconstruction MUST preserve magnitude response while producing a strictly causal
         phase response that reflects real ST phase distortion (differing materially from zero-phase filtering).
      2. Cross-AFE matched-bandwidth harmonization MUST collapse filter-mismatch phantom `ΔST` between a `0.05 Hz`
         clinical cart trace and a `0.50 Hz` causal watch trace of the exact same underlying cardiac cycle.
    """

    def test_minimum_phase_tf_preserves_magnitude_and_is_causally_asymmetric(self):
        f_grid = np.fft.rfftfreq(2048, d=1.0 / FS)
        # 2nd-order 0.5 Hz Butterworth magnitude response
        h_mag = (f_grid ** 2) / np.sqrt((f_grid ** 4) + (0.5 ** 4))
        f_u, h_min = reconstruct_minimum_phase_tf(f_grid, h_mag, n_fft=2048)

        # Passband magnitude match (1 Hz .. 60 Hz)
        pb = (f_u >= 1.0) & (f_u <= 60.0)
        mag_err = float(np.max(np.abs(np.abs(h_min[pb]) - np.interp(f_u[pb], f_grid, h_mag))))
        assert mag_err < 0.02, f"Minimum-phase TF distorted passband magnitude: max_err={mag_err:.4f}"

        # Phase MUST be non-zero near the 0.5 Hz transition skirt (unlike zero-phase real H(f))
        skirt = (f_u >= 0.4) & (f_u <= 2.0)
        assert float(np.max(np.abs(np.angle(h_min[skirt])))) > 0.25, "Reconstructed TF lacks causal phase lag!"

    def test_causal_minimum_phase_hpf_reproduces_phase_distortion_missed_by_zero_phase(self):
        # Synthetic STEMI strip with +0.25 mV ST elevation
        stemi = _synth_periodic_lead(SEG_LEN, hr_bpm=65.0, st_elev_mv=0.25, t_amp_mv=0.35)[None, None, :]
        f_grid = np.fft.rfftfreq(2048, d=1.0 / FS)
        h_mag = (f_grid ** 2) / np.sqrt((f_grid ** 4) + (0.5 ** 4))
        f_u, h_min = reconstruct_minimum_phase_tf(f_grid, h_mag, n_fft=2048)

        y_zero_phase = apply_transfer_function(stemi, f_grid, h_mag)
        y_causal_min = apply_complex_transfer_function(stemi, f_u, h_min)
        # Causal minimum-phase response MUST differ materially from zero-phase magnitude-only output
        diff_rms = float(np.sqrt(np.mean((y_causal_min - y_zero_phase) ** 2)))
        assert diff_rms > 0.03, f"Causal minimum-phase TF collapsed to zero-phase (diff_rms={diff_rms:.4f})!"

    def test_multi_cutoff_causal_iir_and_rail_clipping_augmentation(self):
        rng = np.random.default_rng(7)
        # Build tiny synthetic 8-lead pool with large peaks exceeding watch rail
        base_sig = _synth_periodic_lead(FULL_LEN, hr_bpm=70.0, r_amp_mv=3.2, s_amp_mv=1.8)
        pool = torch.from_numpy(np.tile(base_sig[None, None, :], (8, 8, 1))).to(torch.float16)
        nst = torch.from_numpy(rng.normal(0.0, 0.1, size=(2, FULL_LEN)).astype(np.float32))
        bank = build_causal_iir_kernel_bank(SEG_LEN_4LEAD)
        gen = torch.Generator().manual_seed(77)

        x4_clip, hl4 = augment_base_batch_on_device(
            pool, torch.arange(8), nst, nst, nst, bank, torch.device("cpu"), gen,
            seg_len=SEG_LEN_4LEAD, lead4_prob=0.0, hpf_prob=1.0, rail_clip_prob=1.0,
        )
        assert torch.isfinite(x4_clip).all()
        assert float(hl4.sum()) == 0.0 and float(x4_clip[:, 3, :].abs().max()) == 0.0
        # Gain jitter (<= 1.15x) + DC removal after clipping keeps peak excursions bounded near rail range
        assert float(x4_clip.max()) <= WATCH_RAIL_MAX_MV * 1.4 and float(x4_clip.min()) >= WATCH_RAIL_MIN_MV * 1.6

    def test_cross_afe_harmonization_eliminates_phantom_delta_st_between_cart_and_watch(self):
        # Identical underlying patient ECG (zero true ischemic change!) captured on 0.05 Hz clinical cart vs 0.50 Hz watch
        raw_sig = _synth_periodic_lead(SEG_LEN, hr_bpm=68.0, st_elev_mv=0.22, t_amp_mv=0.35)[None, None, :]
        b_cart, a_cart = butter(2, 0.05 / (0.5 * FS), btype="high")
        b_watch, a_watch = butter(2, 0.50 / (0.5 * FS), btype="high")
        x_cart = lfilter(b_cart, a_cart, raw_sig, axis=-1).astype(np.float32)
        x_watch = lfilter(b_watch, a_watch, raw_sig, axis=-1).astype(np.float32)

        # Unharmonized cross-device difference shows substantial spurious filter-mismatch waveform delta!
        err_unharm = float(np.max(np.abs(x_cart[:, :, 200:] - x_watch[:, :, 200:])))
        assert err_unharm > 0.05, f"Expected noticeable 0.05 Hz vs 0.50 Hz mismatch, got {err_unharm:.4f} mV"

        xc_h, xb_h, info = harmonize_cross_afe_waveforms(x_cart, x_watch, afe_curr_hz=0.05, afe_base_hz=0.50)
        assert info["was_harmonized"] is True and abs(info["matched_cutoff_hz"] - 0.50) < 1e-6
        err_harm = float(np.max(np.abs(xc_h[:, :, 200:] - xb_h[:, :, 200:])))
        assert err_harm < 0.15 * err_unharm, (
            f"Cross-AFE harmonization failed to cancel filter-mismatch delta (before={err_unharm:.4f}, after={err_harm:.4f})"
        )


class TestSpectralHarmonizerInvariants:
    """Verify 42 Hz linear-phase FIR erases 50/60 Hz mains hum with zero phase distortion on ST-T/QRS."""

    def test_42hz_fir_is_exact_linear_phase_preserves_st_and_rejects_50_60hz_mains(self):
        kern = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, num_taps=51)
        k_np = kern.view(-1).numpy()
        # Exact symmetry -> exact linear phase (zero ST phase warp) + unity DC gain
        assert np.allclose(k_np, k_np[::-1], atol=1e-6), "Trunk LPF kernel must be strictly symmetric!"
        assert abs(float(k_np.sum()) - 1.0) < 1e-6

        t = np.arange(SEG_LEN_4LEAD, dtype=np.float32) / float(FS)
        s_5hz = np.sin(2.0 * math.pi * 5.0 * t)
        s_50hz = np.sin(2.0 * math.pi * 50.0 * t)
        s_60hz = np.sin(2.0 * math.pi * 60.0 * t)
        xb = torch.from_numpy(np.stack([s_5hz, s_50hz, s_60hz, s_5hz], axis=0)[None, :, :])
        yb = apply_linear_phase_fir_gpu(xb, kern)[0].numpy()

        # Interior steady-state slice avoiding boundary reflection window
        sl = slice(60, SEG_LEN_4LEAD - 60)
        rms_5_in = float(np.sqrt(np.mean(s_5hz[sl] ** 2)))
        rms_5_out = float(np.sqrt(np.mean(yb[0, sl] ** 2)))
        rms_50_out = float(np.sqrt(np.mean(yb[1, sl] ** 2)))
        rms_60_out = float(np.sqrt(np.mean(yb[2, sl] ** 2)))

        # 5 Hz diagnostic ST/T band preserved with < 1% amplitude loss and zero phase shift (> 0.999 correlation)
        assert abs(rms_5_out / rms_5_in - 1.0) < 0.01
        assert float(np.corrcoef(s_5hz[sl], yb[0, sl])[0, 1]) > 0.999
        # 50 Hz Europe and 60 Hz US mains hum strongly attenuated
        assert rms_50_out / rms_5_in < 0.15, f"50 Hz attenuation too weak: {rms_50_out / rms_5_in:.3f}"
        assert rms_60_out / rms_5_in < 0.02, f"60 Hz attenuation too weak: {rms_60_out / rms_5_in:.4f}"


def test_post_hpf_dry_electrode_wander_survives_causal_hpf():
    """Post-HPF dry-electrode wander must measurably increase <1.5 Hz power even when causal HPF is active."""
    dev = torch.device("cpu")
    base_4 = _synth_periodic_4lead_strip(n=16, t_len=FULL_LEN)
    x_pool = np.zeros((16, 8, FULL_LEN), dtype=np.float16)
    x_pool[:, 0, :] = base_4[:, 0, :]
    x_pool[:, 1, :] = base_4[:, 1, :]
    x_pool[:, 2:7, :] = base_4[:, 2:3, :]
    x_pool_t = torch.from_numpy(x_pool)
    idx_b = torch.arange(16, dtype=torch.long)
    nst = torch.zeros((2, 4000), dtype=torch.float32)
    hpf_bank = build_causal_iir_kernel_bank(SEG_LEN_4LEAD, (0.50,), FS, dev)
    lpf_bank = build_aug_lpf_kernel_bank((35.0,), num_taps=41)

    def _low_freq_frac(x4_t: torch.Tensor) -> float:
        spec = torch.fft.rfft(x4_t.float(), dim=-1)
        pwr = (spec.real**2 + spec.imag**2).mean(dim=(0, 1)).numpy()
        freqs = np.fft.rfftfreq(x4_t.shape[-1], d=1.0 / float(FS))
        lo = pwr[(freqs >= 0.1) & (freqs <= 1.5)].sum()
        tot = pwr.sum() + 1e-12
        return float(lo / tot)

    g1 = torch.Generator(device="cpu").manual_seed(123)
    x_no_dw, _ = augment_clinical_batch_on_device(
        x_pool_t, idx_b, nst, nst, nst, hpf_bank, lpf_bank, dev, g1,
        seg_len=SEG_LEN_4LEAD, lead4_prob=1.0, hpf_prob=1.0, lpf_prob=0.0,
        mains_prob=0.0, wander_prob=0.0, quant_prob=0.0, rail_clip_prob=0.0,
        dry_wander_prob=0.0,
    )
    g2 = torch.Generator(device="cpu").manual_seed(123)
    x_with_dw, _ = augment_clinical_batch_on_device(
        x_pool_t, idx_b, nst, nst, nst, hpf_bank, lpf_bank, dev, g2,
        seg_len=SEG_LEN_4LEAD, lead4_prob=1.0, hpf_prob=1.0, lpf_prob=0.0,
        mains_prob=0.0, wander_prob=0.0, quant_prob=0.0, rail_clip_prob=0.0,
        dry_wander_prob=1.0, lead_gain_lo=0.72, lead_gain_hi=1.42,
    )

    assert torch.isfinite(x_with_dw).all()
    lo_without = _low_freq_frac(x_no_dw)
    lo_with = _low_freq_frac(x_with_dw)
    assert lo_with > lo_without + 0.04, f"Expected post-HPF dry wander to survive (<1.5 Hz frac {lo_without:.3f} -> {lo_with:.3f})"


def test_exact_12lead_reconstruction_from_bip8() -> None:
    rng = np.random.default_rng(123)
    # Random physical mV 8-channel `[I, III, V1, V2, V3, V4, V5, V6]`
    x8 = rng.normal(0.0, 0.4, size=(4, 8, 500)).astype(np.float32)
    bip8 = torch.from_numpy(derive_bipolar_8lead_chest(x8))
    x12 = reconstruct_simultaneous_12lead_from_bip8(bip8).numpy()

    assert x12.shape == (4, 12, 500)
    # Check exact Einthoven/Goldberger frontal leads and exact V1..V6 recovery
    i_lead, iii_lead = x8[:, 0, :], x8[:, 1, :]
    ii_lead = i_lead + iii_lead
    assert np.allclose(x12[:, 0, :], i_lead, atol=1e-5)
    assert np.allclose(x12[:, 1, :], ii_lead, atol=1e-5)
    assert np.allclose(x12[:, 2, :], iii_lead, atol=1e-5)
    assert np.allclose(x12[:, 3, :], -0.5 * (i_lead + ii_lead), atol=1e-5)
    assert np.allclose(x12[:, 4, :], i_lead - 0.5 * ii_lead, atol=1e-5)
    assert np.allclose(x12[:, 5, :], ii_lead - 0.5 * i_lead, atol=1e-5)
    assert np.allclose(x12[:, 6:12, :], x8[:, 2:8, :], atol=1e-5)


def test_controlled_interlead_hr_shift() -> None:
    x = np.sin(np.linspace(0.0, 20.0 * np.pi, 2500))[None, None, :].repeat(2, axis=0).repeat(4, axis=1).astype(np.float32)
    y = inject_controlled_interlead_hr_shift(x, delta_hr_bpm=20.0)
    # Limb leads (0, 1) untouched; chest leads (2, 3) time-stretched
    assert np.allclose(y[:, :2, :], x[:, :2, :])
    assert not np.allclose(y[:, 2:, :], x[:, 2:, :])


def test_synthetic_60s_drift_preserves_shape_and_finite_values() -> None:
    rng = np.random.default_rng(9)
    x = rng.normal(0.0, 0.3, size=(8, 4, 2500)).astype(np.float32)
    y = apply_inter_lead_physiological_drift(x, rr_stretch_max=0.12, resp_amp_mod_max=0.25, seed=99)
    assert y.shape == x.shape
    assert y.dtype == np.float32
    assert np.all(np.isfinite(y))
    # Each lead was independently perturbed
    assert float(np.mean(np.abs(y - x))) > 0.02


def test_j_point_sentinel_allows_wide_qrs_and_matches_hl4_index() -> None:
    """Wide QRS (>=120 ms) is no longer capped at 96 ms and HL4_PHYS_IDX matches extract_base_beats_and_features_gpu."""
    import math

    from asyncwatchnet.core.signal.beats import (
        BEAT_ANCHOR,
        BEAT_LEN,
        HL4_PHYS_IDX,
        _detect_j_idx_from_b8,
        compute_watch_3d_vcg_features_gpu,
        extract_base_beats_and_features_gpu,
    )

    # Synthetic wide-QRS depolarization (152 ms: constant slope across Q_on=50..88, quiet PR/ST outside)
    b8 = torch.zeros((2, 8, BEAT_LEN), dtype=torch.float32)
    t = torch.arange(BEAT_LEN, dtype=torch.float32)
    qrs = torch.clamp((t - BEAT_ANCHOR) * 0.05, min=0.0, max=1.9)
    b8[:] = qrs.view(1, 1, BEAT_LEN)
    valid8 = torch.ones((2, 8), dtype=torch.float32)

    j_idx = _detect_j_idx_from_b8(b8, valid8)
    qrs_ms = (j_idx - BEAT_ANCHOR).float() * (1000.0 / 250.0)
    assert float(qrs_ms.min()) >= 120.0, f"Expected wide QRS >= 120 ms, got {qrs_ms}"

    # Verify 0-ULP 3L invariance of j_idx-anchored 3D VCG features
    lead_sqi = torch.full((2, 4), 0.95, dtype=torch.float32)
    hl3 = torch.zeros(2, dtype=torch.float32)
    b8_a = b8.clone()
    b8_b = b8.clone()
    b8_b[:, 7, :] = 9.99  # corrupt masked V4 channel
    j_a = _detect_j_idx_from_b8(b8_a, torch.cat([valid8[:, :7], torch.zeros(2, 1)], dim=-1))
    j_b = _detect_j_idx_from_b8(b8_b, torch.cat([valid8[:, :7], torch.zeros(2, 1)], dim=-1))
    v_a = compute_watch_3d_vcg_features_gpu(b8_a, lead_sqi, hl3, j_idx=j_a)
    v_b = compute_watch_3d_vcg_features_gpu(b8_b, lead_sqi, hl3, j_idx=j_b)
    assert torch.equal(v_a, v_b)

    # Verify HL4_PHYS_IDX exact slot alignment
    x4 = torch.zeros((2, 4, 624), dtype=torch.float32)
    _, _, phi_4l = extract_base_beats_and_features_gpu(x4, has_lead4=torch.ones(2))
    _, _, phi_3l = extract_base_beats_and_features_gpu(x4, has_lead4=torch.zeros(2))
    assert torch.allclose(phi_4l[:, HL4_PHYS_IDX], torch.full((2,), math.log1p(3.0)), atol=1e-6)
    assert torch.allclose(phi_3l[:, HL4_PHYS_IDX], torch.zeros(2), atol=1e-6)


def test_lead4_gated_phys_indices_zero_in_3l_and_used_tp_frac_uses_active_lead_count() -> None:
    """All 31 LEAD4_GATED_PHYS_INDICES must be 0.0 in 3L mode, and used_tp_frac must normalize by (3 + hl4)."""
    from asyncwatchnet.core.signal.beats import (
        HL4_PHYS_IDX,
        LEAD4_GATED_PHYS_INDICES,
        ORDER_PHYS_DIM,
        extract_base_beats_and_features_gpu,
    )

    # Wide-QRS (140 ms) periodic strip forces TP-plateau fallback on every active lead (`used_tp_frac == 1.0`)
    li = _synth_periodic_lead(SEG_LEN, hr_bpm=70.0, qrs_peak_ms=36.0, m_notch_ms=92.0, qrs_sigma_ms=18.0, r_amp_mv=1.4)
    l3 = _synth_periodic_lead(SEG_LEN, hr_bpm=70.0, qrs_peak_ms=36.0, m_notch_ms=92.0, qrs_sigma_ms=18.0, r_amp_mv=1.1)
    v2 = _synth_periodic_lead(SEG_LEN, hr_bpm=70.0, qrs_peak_ms=36.0, m_notch_ms=92.0, qrs_sigma_ms=18.0, r_amp_mv=1.5)
    v4 = _synth_periodic_lead(SEG_LEN, hr_bpm=70.0, qrs_peak_ms=36.0, m_notch_ms=92.0, qrs_sigma_ms=18.0, r_amp_mv=1.3)
    x4 = _pack_bipolar_4lead(li, l3, v2, v4)

    _, _, phi_3l = extract_base_beats_and_features_gpu(x4, has_lead4=torch.tensor([0.0]))
    _, _, phi_4l = extract_base_beats_and_features_gpu(x4, has_lead4=torch.tensor([1.0]))

    # Every Lead-4-gated index + HL4_PHYS_IDX must be identically 0.0 in 3L mode
    gated_all = [*LEAD4_GATED_PHYS_INDICES, HL4_PHYS_IDX]
    assert float(phi_3l[:, gated_all].abs().max().item()) == 0.0
    assert len(LEAD4_GATED_PHYS_INDICES) == 31

    # used_tp_frac is slot 73 inside rlocked_78 -> ORDER_PHYS_DIM + 73 = 117
    used_tp_idx = ORDER_PHYS_DIM + 73
    assert torch.allclose(phi_3l[:, used_tp_idx], phi_4l[:, used_tp_idx], atol=1e-5)
    assert float(phi_3l[0, used_tp_idx].item()) > math.log1p(3.0 * 0.90)


def test_j_point_rolling_max_ignores_m_notch_zero_crossing_on_wide_lbbb() -> None:
    """5-sample forward rolling-max prevents a brief LBBB M-notch dV/dt=0 crossing from clamping J to 60 ms."""
    from asyncwatchnet.core.signal.beats import BEAT_ANCHOR, BEAT_LEN, _detect_j_idx_from_b8

    t_ms = (np.arange(BEAT_LEN, dtype=np.float32) - float(BEAT_ANCHOR)) * (1000.0 / float(FS))
    # Wide M-notched LBBB QRS (peaks at +32 ms and +92 ms, local saddle/notch with dV/dt=0 right around +62 ms!)
    beat = (
        1.15 * np.exp(-0.5 * ((t_ms - 32.0) / 11.0) ** 2)
        + 1.15 * np.exp(-0.5 * ((t_ms - 92.0) / 13.0) ** 2)
        - 0.25 * np.exp(-0.5 * ((t_ms - 250.0) / 38.0) ** 2)
    ).astype(np.float32)
    b8 = torch.from_numpy(beat).view(1, 1, BEAT_LEN).expand(1, 8, BEAT_LEN).clone()
    valid8 = torch.ones((1, 8), dtype=torch.float32)

    j_idx = _detect_j_idx_from_b8(b8, valid8)
    qrs_ms = (j_idx - BEAT_ANCHOR).float() * (1000.0 / float(FS))
    assert float(qrs_ms.min()) >= 120.0, f"M-notch zero-crossing prematurely clamped J-point: qrs_ms={qrs_ms}"


def test_vcg_segments_anchor_dynamically_to_j_point_with_3l_isolation() -> None:
    """3D VCG QRS, ST-T, and T-loop features must shift with dynamic j_idx while maintaining 0-ULP 3L isolation."""
    from asyncwatchnet.core.signal.beats import (
        BEAT_ANCHOR,
        BEAT_LEN,
        compute_watch_3d_vcg_features_gpu,
    )

    t_ms = (np.arange(BEAT_LEN, dtype=np.float32) - float(BEAT_ANCHOR)) * (1000.0 / float(FS))
    b8 = torch.zeros((2, 8, BEAT_LEN), dtype=torch.float32)
    # Orthogonal synthetic X/Y/Z leads with distinct wide QRS (+0..136 ms) and discordant T-wave (+240..360 ms)
    b8[:, 0, :] = torch.from_numpy(1.2 * np.exp(-0.5 * ((t_ms - 45.0) / 18.0) ** 2) + 0.9 * np.exp(-0.5 * ((t_ms - 105.0) / 16.0) ** 2))
    b8[:, 1, :] = torch.from_numpy(0.8 * np.exp(-0.5 * ((t_ms - 70.0) / 22.0) ** 2) - 0.5 * np.exp(-0.5 * ((t_ms - 280.0) / 35.0) ** 2))
    b8[:, 6, :] = torch.from_numpy(-1.3 * np.exp(-0.5 * ((t_ms - 85.0) / 20.0) ** 2) + 0.6 * np.exp(-0.5 * ((t_ms - 295.0) / 35.0) ** 2))
    b8[:, 7, :] = 0.5 * b8[:, 6, :]
    lead_sqi = torch.full((2, 4), 0.95, dtype=torch.float32)

    j_narrow = torch.full((2, 8), BEAT_ANCHOR + 16, dtype=torch.int64)  # 64 ms
    j_wide = torch.full((2, 8), BEAT_ANCHOR + 34, dtype=torch.int64)    # 136 ms
    vcg_narrow = compute_watch_3d_vcg_features_gpu(b8, lead_sqi, torch.ones(2), j_idx=j_narrow)
    vcg_wide = compute_watch_3d_vcg_features_gpu(b8, lead_sqi, torch.ones(2), j_idx=j_wide)

    assert torch.isfinite(vcg_narrow).all() and torch.isfinite(vcg_wide).all()
    assert float((vcg_wide - vcg_narrow).abs().max().item()) > 0.05

    # Strict 0-ULP 3L invariance when V4 channel (index 7) is corrupted
    b8_corrupt = b8.clone()
    b8_corrupt[:, 7, :] = -77.0
    vcg_3l_a = compute_watch_3d_vcg_features_gpu(b8, lead_sqi, torch.zeros(2), j_idx=j_wide)
    vcg_3l_b = compute_watch_3d_vcg_features_gpu(b8_corrupt, lead_sqi, torch.zeros(2), j_idx=j_wide)
    assert torch.equal(vcg_3l_a, vcg_3l_b)


def test_adaptive_isoelectric_tp_late_guard_rejects_prolonged_qt_tail() -> None:
    """Late TP candidate [176:196] must be rejected when RR < 0.90 s or shifted >= 0.08 mV from pre-P TP."""
    t_rel = (np.arange(BEAT_LEN) - BEAT_ANCHOR) * (1000.0 / float(FS))
    beat = _synth_single_beat(t_rel, st_elev_mv=0.0)
    # Slightly noisy pre-P TP around 0.00 mV and noisy PR so TP fallback activates
    beat[2:22] = np.linspace(-0.015, 0.015, 20, dtype=np.float32)
    beat[BEAT_ANCHOR - 10 : BEAT_ANCHOR - 2] = np.array([0.08, -0.08, 0.08, -0.08, 0.08, -0.08, 0.08, -0.08], dtype=np.float32)
    # Flat prolonged-QT T-tail sitting at +0.18 mV in tp_late [176:196] (zero variance, so naive std-only picks it!)
    beat[176:196] = 0.18
    beats_t = torch.from_numpy(beat.astype(np.float32)).view(1, 1, BEAT_LEN)

    # Case 1: RR = 0.85 s (< 0.90 s) -> must reject tp_late and keep pre-P TP (~0.00 mV)
    iso_fast, _, used_tp_fast = compute_adaptive_isoelectric_baseline_gpu(beats_t, torch.tensor([0.85]))
    assert float(used_tp_fast[0, 0]) == 1.0
    assert abs(float(iso_fast[0, 0, 0])) < 0.03

    # Case 2: RR = 1.05 s (>= 0.90 s) but |tp_late - tp_pre| = 0.18 mV >= 0.08 mV -> still must reject tp_late!
    iso_slow, _, used_tp_slow = compute_adaptive_isoelectric_baseline_gpu(beats_t, torch.tensor([1.05]))
    assert float(used_tp_slow[0, 0]) == 1.0
    assert abs(float(iso_slow[0, 0, 0])) < 0.03


def test_soft_sqi_weight_ramps_continuously_and_preserves_3l_isolation() -> None:
    """_soft_sqi_weight must remove the hard 0.35 cliff on virtual 8-lead reconstruction while keeping 0-ULP 3L."""
    from asyncwatchnet.core.signal.beats import (
        BEAT_LEN,
        _soft_sqi_weight,
        reconstruct_virtual_8lead_beats,
    )

    grid = torch.tensor([0.0, 0.225, 0.34, 0.35, 0.36, 0.475, 0.95], dtype=torch.float32)
    w = _soft_sqi_weight(grid, sqi_thresh=0.35, half_width=0.125)
    assert float(w[0]) == 0.0 and float(w[1]) == 0.0
    assert abs(float(w[3]) - 0.5) < 1e-6
    assert float(w[5]) == 1.0 and float(w[6]) == 1.0
    # Smooth across 0.35: jump between 0.34 and 0.36 is only 0.08 (never a 1.0 binary cliff!)
    assert abs(float(w[4] - w[2]) - 0.08) < 1e-5

    beats4 = torch.randn((1, 4, BEAT_LEN), generator=torch.Generator().manual_seed(91))
    b8_lo = reconstruct_virtual_8lead_beats(beats4, torch.tensor([[0.34, 0.90, 0.90, 0.90]]), torch.tensor([1.0]))
    b8_hi = reconstruct_virtual_8lead_beats(beats4, torch.tensor([[0.36, 0.90, 0.90, 0.90]]), torch.tensor([1.0]))
    # Continuous transition across 0.35 (small perturbation produces bounded small output delta)
    assert float((b8_hi - b8_lo).abs().max().item()) < 0.25 * float(beats4[:, 0, :].abs().max().item())

    # 3L isolation: corrupting Lead 4 beat and SQI produces 0-ULP identical virtual beats when hl4 == 0
    beats4_c = beats4.clone()
    beats4_c[:, 3, :] = 99.0
    b8_3l_a = reconstruct_virtual_8lead_beats(beats4, torch.tensor([[0.90, 0.90, 0.90, 0.10]]), torch.tensor([0.0]))
    b8_3l_b = reconstruct_virtual_8lead_beats(beats4_c, torch.tensor([[0.90, 0.90, 0.90, 0.99]]), torch.tensor([0.0]))
    assert torch.equal(b8_3l_a, b8_3l_b)




