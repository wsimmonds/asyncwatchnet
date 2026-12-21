"""Pure causal watch AFE filters, 42 Hz linear-phase FIR harmonizer, minimum-phase Bode, and cross-AFE harmonization."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, lfilter

from .dsp import FS, SEG_LEN

WATCH_HPF_CUTOFFS_HZ: Tuple[float, ...] = (0.30, 0.50, 0.67)


WATCH_RAIL_MIN_MV = -1.25  # ~-12.5 mm soft-margin rail


WATCH_RAIL_MAX_MV = 2.25   # ~+22.5 mm soft-margin rail


TRUNK_LPF_CUTOFF_HZ = 42.0


TRUNK_LPF_TAPS = 51


def build_causal_highpass_conv_kernel(
    seg_len: int = SEG_LEN,
    cutoff_hz: float = 0.5,
    fs: int = FS,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Precompute exact LTI causal 2nd-order Butterworth high-pass `conv1d` kernel matching `scipy.signal.lfilter`."""
    dev = device if device is not None else torch.device("cpu")
    b_hp, a_hp = butter(2, cutoff_hz / (0.5 * fs), btype="high")
    impulse = np.zeros(seg_len, dtype=np.float64)
    impulse[0] = 1.0
    h_imp = lfilter(b_hp, a_hp, impulse).astype(np.float32)
    h_rev = np.ascontiguousarray(h_imp[::-1])
    return torch.from_numpy(h_rev).to(device=dev, dtype=torch.float32).view(1, 1, seg_len)


def apply_causal_hpf_on_device(x3: torch.Tensor, h_rev_kernel: torch.Tensor) -> torch.Tensor:
    bsz, n_ch, t_len = x3.shape
    flat = x3.reshape(bsz * n_ch, 1, t_len)
    filt = F.conv1d(flat, h_rev_kernel, padding=t_len - 1)[..., :t_len]
    return filt.reshape(bsz, n_ch, t_len)


def reconstruct_minimum_phase_tf(
    f_grid: np.ndarray,
    h_mag: np.ndarray,
    n_fft: int = 2048,
    eps: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct causal minimum-phase complex transfer function `H_min(f)` from magnitude Bode `|H(f)|`.

    Magnitude-only frequency filtering (`apply_transfer_function`) enforces zero-phase symmetry, omitting the
    causal phase lag of commercial `0.5 Hz` smartwatch IIR high-pass filters (which causes substantial PR-referenced
    ST60 attenuation and J-point shift). Using the real cepstrum / discrete Hilbert transform recovers the unique
    causal minimum-phase spectrum preserving `|H_min(f)| == |H(f)|` with a strictly causal impulse response.
    """
    fg = np.asarray(f_grid, dtype=np.float64)
    hm = np.clip(np.asarray(h_mag, dtype=np.float64), eps, 4.0)
    f_uniform = np.fft.rfftfreq(n_fft, d=1.0 / float(FS))
    mag_u = np.clip(np.interp(f_uniform, fg, hm), eps, 4.0)

    # Even log-magnitude spectrum -> real cepstrum -> causal minimum-phase cepstrum window
    log_mag = np.log(mag_u)
    cepstrum = np.fft.irfft(log_mag, n=n_fft)
    w = np.zeros(n_fft, dtype=np.float64)
    w[0] = 1.0
    w[1 : n_fft // 2] = 2.0
    if n_fft % 2 == 0:
        w[n_fft // 2] = 1.0
    min_phase_spec = np.fft.rfft(cepstrum * w, n=n_fft)
    h_complex = np.exp(min_phase_spec)
    # Zero exact DC gain cleanly if input magnitude was near-zero at 0 Hz
    if float(np.interp(0.0, fg, np.asarray(h_mag, dtype=np.float64))) <= 0.02:
        h_complex[0] = 0.0 + 0.0j
    return f_uniform, h_complex.astype(np.complex128)


def apply_complex_transfer_function(
    x_arr: np.ndarray,
    f_grid: np.ndarray,
    h_complex: np.ndarray,
) -> np.ndarray:
    """Apply a causal complex transfer function `H(f)` (magnitude + phase) to `(N, C, T)` waveforms via linear convolution."""
    x = np.asarray(x_arr, dtype=np.float64)
    if x.ndim == 2:
        x = x[None, :, :]
        squeeze_b = True
    else:
        squeeze_b = False
    _n, _c, t_len = x.shape
    n_fft_ir = max(2 * (len(f_grid) - 1), 256)
    h_ir = np.fft.irfft(np.asarray(h_complex, dtype=np.complex128), n=n_fft_ir)
    # Keep causal half of impulse response for linear convolution (no circular wrap-around!)
    ir_len = min(n_fft_ir // 2, max(t_len, 256))
    h_causal = h_ir[:ir_len]
    n_conv = 1
    while n_conv < t_len + ir_len - 1:
        n_conv *= 2
    h_fft = np.fft.rfft(h_causal, n=n_conv)
    x_fft = np.fft.rfft(x, n=n_conv, axis=-1)
    y = np.fft.irfft(x_fft * h_fft[None, None, :], n=n_conv, axis=-1)[..., :t_len].astype(np.float32)
    return y[0] if squeeze_b else y


def build_causal_iir_kernel_bank(
    seg_len: int,
    cutoffs_hz: Sequence[float] = WATCH_HPF_CUTOFFS_HZ,
    fs: int = FS,
    device: torch.device | None = None,
) -> List[torch.Tensor]:
    """Build GPU bank of exact causal 2nd-order Butterworth IIR high-pass kernels spanning commercial smartwatch cutoffs."""
    dev = device if device is not None else torch.device("cpu")
    return [build_causal_highpass_conv_kernel(seg_len, float(fc), fs, dev) for fc in cutoffs_hz]


def harmonize_cross_afe_waveforms(
    x_curr: np.ndarray,
    x_base: np.ndarray,
    afe_curr_hz: float,
    afe_base_hz: float,
    fs: int = FS,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Matched-bandwidth pre-filtering for cross-device longitudinal subtraction (`AFE_curr != AFE_base`).

    Subtracting a baseline captured on a `0.50 Hz` causal smartwatch from an acute recording on a `0.05 Hz` clinical
    cart (or vice versa) introduces spurious `ΔST` purely from filter-cutoff mismatch. Filtering both waveforms
    through a common causal Butterworth high-pass filter at `max(afe_curr_hz, afe_base_hz)` restores matched
    bandwidth before QRS lag alignment and subtraction.
    """
    xc = np.asarray(x_curr, dtype=np.float32)
    xb = np.asarray(x_base, dtype=np.float32)
    fc_c = float(afe_curr_hz)
    fc_b = float(afe_base_hz)
    if abs(fc_c - fc_b) <= 1e-3:
        return xc.copy(), xb.copy(), {"was_harmonized": False, "matched_cutoff_hz": fc_c}

    f_match = max(fc_c, fc_b)
    b_hp, a_hp = butter(2, f_match / (0.5 * float(fs)), btype="high")
    # Apply matched causal HPF to whichever waveform has the wider (lower-cutoff) bandwidth; if both differ meaningfully
    # from the common cascade, apply to both when f_match > min so their transfer responses align closely.
    xc_out = lfilter(b_hp, a_hp, xc, axis=-1).astype(np.float32) if fc_c < f_match - 1e-3 else xc.copy()
    xb_out = lfilter(b_hp, a_hp, xb, axis=-1).astype(np.float32) if fc_b < f_match - 1e-3 else xb.copy()
    return xc_out, xb_out, {"was_harmonized": True, "matched_cutoff_hz": f_match}


def build_linear_phase_lpf_kernel(
    cutoff_hz: float = TRUNK_LPF_CUTOFF_HZ,
    num_taps: int = TRUNK_LPF_TAPS,
    fs: float = float(FS),
) -> torch.Tensor:
    """Build exact symmetric Hann-windowed sinc linear-phase low-pass FIR kernel `(1, 1, num_taps)` with unity DC gain.

    Why symmetric linear-phase FIR at `42 Hz`:
      - Exact zero phase distortion across the entire ST-T (`0.05-10 Hz`) and QRS (`5-35 Hz`) diagnostic passband.
      - Strongly attenuates both European `50 Hz` and North American `60 Hz` mains hum plus `> 45 Hz` raw cart
        noise-floor fingerprints that caused `+2.0` logit shift on unseen `40 Hz`-filtered hospital carts.
    """
    n_t = int(num_taps)
    if n_t % 2 == 0:
        n_t += 1
    half = n_t // 2
    n = np.arange(-half, half + 1, dtype=np.float64)
    fc = float(cutoff_hz) / float(fs)
    sinc_h = 2.0 * fc * np.sinc(2.0 * fc * n)
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_t, dtype=np.float64) / float(n_t - 1))
    h = sinc_h * win
    h = h / max(float(h.sum()), 1e-12)
    return torch.from_numpy(h.astype(np.float32)).view(1, 1, n_t)


def build_aug_lpf_kernel_bank(
    cutoffs_hz: Sequence[float] = (25.0, 30.0, 35.0),
    num_taps: int = 41,
    fs: float = float(FS),
) -> List[torch.Tensor]:
    """Precompute linear-phase FIR low-pass kernels for smooth-watch / hospital-cart AFE augmentation."""
    return [build_linear_phase_lpf_kernel(fc, num_taps=num_taps, fs=fs) for fc in cutoffs_hz]


def apply_linear_phase_fir_gpu(x4: torch.Tensor, kernel_11k: torch.Tensor) -> torch.Tensor:
    """Apply symmetric linear-phase FIR `(1, 1, K)` across `(B, C, T)` with reflection padding (zero edge transient)."""
    bsz, n_ch, t_len = x4.shape
    k_len = int(kernel_11k.shape[-1])
    pad = k_len // 2
    x_flat = x4.reshape(bsz * n_ch, 1, t_len)
    x_pad = F.pad(x_flat, (pad, pad), mode="reflect") if t_len > pad else F.pad(x_flat, (pad, pad), mode="replicate")
    y_flat = F.conv1d(x_pad, kernel_11k.to(device=x4.device, dtype=x4.dtype))
    return y_flat.view(bsz, n_ch, t_len)

