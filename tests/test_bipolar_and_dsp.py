"""Unit tests for Einthoven bipolar lead physics, sequential slicing, and Beat-Consistency SQI."""

from __future__ import annotations

import numpy as np

from asyncwatchnet.dsp import (
    FS,
    SEG_LEN,
    beat_consistency_sqi_3seg,
    compute_strip_sqis,
    derive_bipolar_chest_leads,
    slice_sequential_windows,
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
