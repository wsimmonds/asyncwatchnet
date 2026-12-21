"""AsyncWatchNet: Asynchronous sequential smartwatch ECG triage with 2D split-conformal abstention."""

from __future__ import annotations

__version__ = "0.1.0"

_LAZY_EXPORTS = {
    "AsyncWatchNetClinical": ("core.models.clinical", "AsyncWatchNetClinical"),
    "load_clinical_checkpoint": ("core.models.clinical", "load_clinical_checkpoint"),
    "infer_ensemble_logits_and_sqi": ("core.models.clinical", "infer_ensemble_logits_and_sqi"),
    "LeadPolarityGuardNet": ("core.models.polarity_guard", "LeadPolarityGuardNet"),
    "load_polarity_guard_checkpoint": ("core.models.polarity_guard", "load_polarity_guard_checkpoint"),
    "run_polarity_guard_prefilter": ("core.models.polarity_guard", "run_polarity_guard_prefilter"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod_rel, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(f".{mod_rel}", __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
