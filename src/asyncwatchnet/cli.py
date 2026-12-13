"""Command-line entrypoint (`asyncwatchnet`) for weight verification, deterministic reproduction, and training."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .evaluate import (
    resolve_device,
    run_external_and_controls_suite,
    run_internal_and_smartwatch_suite,
    run_roc_curves_suite,
    run_synchronous_controls_suite,
    run_unipolar_stress_suite,
    verify_checkpoints,
)
from .providers import ProviderConfigError, TrainingConfig, get_provider, list_providers
from .report import generate_all_report_outputs


def _print_internal_summary(res: dict) -> None:
    m = res["fold10_regimes"]["bipolar_cr2"]
    b = res["fold10_bootstrap_1000"]
    ac = res["fold10_acute_vs_chronic"]
    rep = res["table4_repeat_scan_0db"]["symmetric_bonferroni_0025_0025"]["plus_9db"]
    print("\n=== PTB-XL Held-Out Fold 10 (N = 2,198 ECGs; 1,904 Unique Patients) ===")
    print(f"  Bipolar (I, III, CR2) AUROC : {m['auroc']:.4f} (95% CI {b['auroc_ci95'][0]:.4f}-{b['auroc_ci95'][1]:.4f})")
    print(f"  Somers' D_xy / AUPRC        : {m['somers_dxy']:.4f} / {m['auprc']:.4f} (vs 0.1838 baseline)")
    print(f"  Acute/Subacute vs Chronic   : {ac['acute_subacute_mi']['auroc']:.4f} (n=39) / {ac['chronic_old_mi']['auroc']:.4f} (n=365)")
    print(f"  Automated Decision Rate     : {m['decision_rate_pct']:.1f}% (counts: {m['counts']})")
    print(f"  Marginal FA / Missed MI     : {m['marg_fa_pct']:.1f}% / {m['marg_miss_pct']:.1f}% (NPV {m['npv_pct']:.2f}%)")
    print(f"  Simel 3-Zone LRs            : LR(T+)={m['lr_pos']:.2f}, LR(T?)={m['lr_abst']:.2f}, LR(T-)={m['lr_neg']:.3f}")
    print(f"  0->+9 dB Symm. Bonferroni   : Cov={rep['decision_rate_pct']:.1f}%, Marg Miss={rep['marg_miss_pct']:.1f}%, LR(T-)={rep['lr_neg']:.3f}")
    watches = res.get("dsp_g59m_vn30_simulator_audit", {}).get("watches", {})
    if watches:
        print("\n=== Commercial Smartwatch Paired Harmonic-Masked Bode Transfer (PhysioNet g59m-vn30) ===")
        for slug, sw in watches.items():
            pm = sw["paired_harmonic_bode_0122hz"]
            dname = sw.get("device_name", slug)
            print(
                f"  {dname:24s}: AUROC={pm['auroc']:.4f} | Cov={pm['decision_rate_pct']:.1f}% | "
                f"Marg FA/Miss={pm['marg_fa_pct']:.1f}%/{pm['marg_miss_pct']:.1f}% | LR(T-)={pm['lr_neg']:.3f}"
            )


def _print_external_summary(res: dict) -> None:
    sync_u = res["matched_250hz_synchronous_controls"]["unipolar_10s_matched_250hz_sync_control"]
    sync_b = res["matched_250hz_synchronous_controls"]["bipolar_3_33s_matched_250hz_sync_control"]
    c0 = res["chapman_full_clean_async"]
    c6 = res["chapman_full_6db_nstdb_async"]
    fa = c0["false_alarm_pathology_audit"]
    print("\n=== Matched-Backbone 250 Hz Synchronous Controls (PTB-XL Fold 10) ===")
    print(
        f"  SyncWatchNetUnipolar (10 s) : Sync AUROC={sync_u['0_clean_synchronous']['auroc']:.4f} -> "
        f"Async AUROC={sync_u['1_sequential_async']['auroc']:.4f} (Sel FA {sync_u['1_sequential_async']['sel_fa']:.1f}%)"
    )
    print(
        f"  SyncWatchNet (3.33 s CR2)   : Sync AUROC={sync_b['synchronous_3_33s_cr2']['auroc']:.4f} -> "
        f"Disjoint Seq AUROC={sync_b['disjoint_sequential_3_33s_cr2']['auroc']:.4f} "
        f"(Sel FA {sync_b['disjoint_sequential_3_33s_cr2']['sel_fa_pct']:.1f}%)"
    )
    print("\n=== Chapman-Shaoxing-Ningbo Zero-Shot External Validation (N = 45,150; 123 Strict MIs) ===")
    print(
        f"  Clean Sequential CR2        : AUROC={c0['auroc']:.4f} ({c0['auroc_ci95'][0]:.4f}-{c0['auroc_ci95'][1]:.4f}) | "
        f"AUPRC={c0['auprc']:.4f} | Decision={c0['decision_rate_pct']:.1f}% | MI Coverage={c0['conformal_mi_coverage_pct']:.1f}% | "
        f"LR(T+)={c0['lr_pos']:.1f}, LR(T-)={c0['lr_neg']:.3f}"
    )
    print(
        f"  +6 dB NSTDB Sequential CR2  : AUROC={c6['auroc']:.4f} ({c6['auroc_ci95'][0]:.4f}-{c6['auroc_ci95'][1]:.4f}) | "
        f"Decision={c6['decision_rate_pct']:.1f}% | MI Coverage={c6['conformal_mi_coverage_pct']:.1f}% | "
        f"Marg Miss={c6['marg_miss_pct']:.1f}% | LR(T-)={c6['lr_neg']:.3f}"
    )
    print(
        f"  Non-164865005 Alert Audit   : {fa['with_any_ischemic_stt_or_mimic']['n']}/{fa['n_false_alarms_total']} "
        f"({fa['with_any_ischemic_stt_or_mimic']['pct']:.1f}%) carry ischemic ST-T or LBBB/LVH/RBBB codes"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="asyncwatchnet",
        description="Immutable reproduction and training CLI for AsyncWatchNet 3-lead smartwatch MI triage.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pv = sub.add_parser("verify-weights", help="Verify SHA-256 digests and PyTorch deserialization of all model checkpoints.")
    pv.add_argument("--weights-dir", default="weights", help="Directory containing .pt checkpoints and SHA256SUMS.")

    pr = sub.add_parser("reproduce", help="Deterministically reproduce experimental benchmarks and JSON artifacts.")
    pr.add_argument(
        "--suite",
        choices=("all", "fast", "internal", "controls", "external", "roc"),
        default="all",
        help="'all' runs PTB-XL + smartwatches + sync controls + 45k Chapman + ROC curves; 'fast' skips 45k Chapman download.",
    )
    pr.add_argument("--cache-dir", default=".cache", help="Dataset cache directory (auto-downloads missing PhysioNet data).")
    pr.add_argument("--weights-dir", default="weights", help="Directory containing locked .pt checkpoints.")
    pr.add_argument("--out-dir", default="artifacts", help="Output directory for JSON evidence artifacts.")
    pr.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda, or mps.")

    prep = sub.add_parser("report", help="Render all manuscript tables (MD/CSV), SVG figures, and traceability_manifest.json from JSON artifacts.")
    prep.add_argument("--artifacts-dir", default="artifacts", help="Directory containing reproduced JSON artifacts.")
    prep.add_argument("--out-dir", default="artifacts/report", help="Output directory for tables, figures, and manifest.")

    pt = sub.add_parser("train", help="Train model checkpoints from scratch on PTB-XL Folds 1-8 (auto-resumes interrupted runs).")
    pt.add_argument("--provider", choices=tuple(list_providers()), default="local", help="Compute provider (local or modal).")
    pt.add_argument("--target", choices=("all", "bipolar", "unipolar", "controls"), default="all")
    pt.add_argument("--cache-dir", default=".cache", help="Dataset cache directory (used by local provider).")
    pt.add_argument("--out-dir", default="weights.retrained", help="Local output directory for trained checkpoints.")
    pt.add_argument("--device", default="auto", help="Local compute device: auto, cpu, cuda, or mps.")
    pt.add_argument("--gpu", default=None, help="Remote GPU type for cloud providers (e.g. L4, T4, A10G, A100).")
    pt.add_argument("--env-file", default=".env", help="Path to .env file for cloud provider credentials (default: .env).")
    pt.add_argument("--parallel", action="store_true", help="Fan out independent seeds across multiple cloud GPUs in parallel (Modal only).")
    pt.add_argument("--no-resume", action="store_true", help="Ignore existing partial/completed checkpoints and retrain from epoch 1.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()

    if args.command == "verify-weights":
        verified = verify_checkpoints(args.weights_dir)
        for fname, status in verified.items():
            print(f"[OK] {fname:28s} {status}")
        return 0

    if args.command == "reproduce":
        verify_checkpoints(args.weights_dir)
        dev = resolve_device(args.device)
        print(f"[asyncwatchnet] Running suite='{args.suite}' on device='{dev}' (cache='{args.cache_dir}')")

        if args.suite in ("all", "fast", "internal"):
            res_int = run_internal_and_smartwatch_suite(
                cache_dir=args.cache_dir,
                weights_dir=args.weights_dir,
                out_dir=args.out_dir,
                device=dev,
                include_smartwatches=True,
            )
            _print_internal_summary(res_int)
            run_unipolar_stress_suite(
                cache_dir=args.cache_dir,
                weights_dir=args.weights_dir,
                out_dir=args.out_dir,
                device=dev,
            )

        if args.suite in ("fast", "controls"):
            os.makedirs(args.out_dir, exist_ok=True)
            sync_res = run_synchronous_controls_suite(args.cache_dir, args.weights_dir, dev)
            if args.suite == "controls":
                with open(os.path.join(args.out_dir, "synchronous_controls.json"), "w") as f:
                    json.dump(sync_res, f, indent=2)
            sync_u = sync_res["unipolar_10s_matched_250hz_sync_control"]
            sync_b = sync_res["bipolar_3_33s_matched_250hz_sync_control"]
            print(
                f"\n[OK] Matched 250 Hz Sync Controls: Unipolar {sync_u['0_clean_synchronous']['auroc']:.4f} -> "
                f"{sync_u['1_sequential_async']['auroc']:.4f} | Bipolar 3.33s {sync_b['synchronous_3_33s_cr2']['auroc']:.4f} -> "
                f"{sync_b['disjoint_sequential_3_33s_cr2']['auroc']:.4f}"
            )

        if args.suite in ("all", "external"):
            res_ext = run_external_and_controls_suite(
                cache_dir=args.cache_dir,
                weights_dir=args.weights_dir,
                out_dir=args.out_dir,
                device=dev,
            )
            _print_external_summary(res_ext)

        if args.suite in ("all", "roc"):
            roc_res = run_roc_curves_suite(
                cache_dir=args.cache_dir,
                weights_dir=args.weights_dir,
                out_dir=args.out_dir,
                device=dev,
            )
            cdict = roc_res["curves"]
            print(
                f"\n[OK] Empirical ROC Curves: 12L={cdict['hospital_12lead_fold10']['auroc']:.4f} | "
                f"3L-CR2={cdict['asyncwatchnet_bipolar_cr2_fold10']['auroc']:.4f} | "
                f"Chapman45k={cdict['chapman_45k_external_cr2']['auroc']:.4f} | "
                f"1L-Wrist={cdict['wrist_1lead_fold10']['auroc']:.4f} | "
                f"SyncSeq={cdict['syncwatchnet_collapsed_seq_cr2_fold10']['auroc']:.4f}"
            )

        if args.suite == "all":
            rep_dir = os.path.join(args.out_dir, "report")
            manifest = generate_all_report_outputs(args.out_dir, rep_dir)
            print(
                f"\n[OK] Generated 6 tables (MD/CSV), 4 SVG figures, and traceability manifest "
                f"({manifest['traced_metric_count']} traced values) -> {os.path.abspath(rep_dir)}"
            )

        print(f"\n[OK] Completed suite='{args.suite}' in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}")
        return 0

    if args.command == "report":
        manifest = generate_all_report_outputs(args.artifacts_dir, args.out_dir)
        html_path = os.path.abspath(os.path.join(args.out_dir, manifest["report_html"]))
        print(
            f"[OK] Rendered HTML report ({html_path}), 6 tables (MD/CSV), 4 SVG figures, "
            f"and traceability_manifest.json ({manifest['traced_metric_count']} traced values)"
        )
        return 0

    if args.command == "train":
        cfg = TrainingConfig(
            target=args.target,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            device=args.device,
            resume=not args.no_resume,
            gpu=args.gpu,
            env_file=args.env_file,
            parallel=args.parallel,
        )
        try:
            provider = get_provider(args.provider)
            written = provider.run(cfg)
        except ProviderConfigError as exc:
            print(f"\n{exc}\n", file=sys.stderr)
            return 2
        for pth in written:
            print(f"[OK] Ready checkpoint: {pth}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
