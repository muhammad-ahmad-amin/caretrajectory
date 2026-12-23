"""Idea 3: Calibration, utility-aligned thresholds, and causal persistence/cooldown alarm control."""

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import (
    compute_clinical_metrics,
    compute_physionet_utility,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    select_threshold,
)
from src.implementation import brier_score_loss

logger = logging.getLogger("CareTrajectory.AlarmPolicy")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [CareTrajectory.AlarmPolicy] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (weighted mean absolute gap across probability bins)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if len(yt) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(yt))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(yt[mask])) - float(np.mean(yp[mask])))
    return float(ece)


def apply_causal_alarm_policy(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    persistence_k: int = 1,
    cooldown_hours: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal, per-patient alarm policy.

    Returns:
      - active_mask: 1 if the patient has >= persistence_k consecutive hours >= threshold
                     up to and including current hour t (no lookahead).
      - alert_events: 1 when a NEW bedside alert fires (respecting cooldown_hours
                      since the previous alert event for that patient).
    """
    n = len(df)
    active_mask = np.zeros(n, dtype=np.int32)
    alert_events = np.zeros(n, dtype=np.int32)

    if n == 0:
        return active_mask, alert_events

    pids = df["patient_id"].to_numpy()
    times = df["ICULOS"].to_numpy(dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)

    # Group row indices per patient sorted chronologically by ICULOS
    order = np.lexsort((times, pids.astype(str)))
    pids_sorted = pids[order].astype(str)
    times_sorted = times[order]
    above_sorted = p_arr[order] >= float(threshold)

    # Walk each contiguous patient slice
    start = 0
    while start < n:
        end = start + 1
        pid = pids_sorted[start]
        while end < n and pids_sorted[end] == pid:
            end += 1

        streak = 0
        last_alert_time = -np.inf
        for pos in range(start, end):
            if above_sorted[pos]:
                streak += 1
            else:
                streak = 0

            if streak >= persistence_k:
                orig_idx = order[pos]
                active_mask[orig_idx] = 1
                t_now = times_sorted[pos]
                if (t_now - last_alert_time) >= float(cooldown_hours):
                    alert_events[orig_idx] = 1
                    last_alert_time = t_now

        start = end

    return active_mask, alert_events


def compute_alarm_event_stats(
    df: pd.DataFrame,
    active_mask: np.ndarray,
    alert_events: np.ndarray,
) -> Dict[str, Any]:
    """Computes patient-level alarm burden, lead time, and official utility."""
    yt = df["SepsisLabel"].to_numpy(dtype=np.int32)
    pids = df["patient_id"].to_numpy()
    times = df["ICULOS"].to_numpy(dtype=np.float32)

    # Official utility evaluated on active_mask (binary prediction per hour)
    utility = compute_physionet_utility(
        y_true=yt,
        y_prob=active_mask.astype(np.float64),
        patient_ids=pids,
        times=times,
        threshold=0.5,
    )

    total_septic_patients = 0
    caught_septic_patients = 0
    lead_times: List[float] = []
    nonseptic_hours = 0
    nonseptic_alert_events = 0
    nonseptic_alert_hours = 0

    work = pd.DataFrame({
        "patient_id": pids,
        "ICULOS": times,
        "SepsisLabel": yt,
        "active": active_mask,
        "event": alert_events,
    })

    for _, grp in work.groupby("patient_id", sort=False):
        grp = grp.sort_values("ICULOS")
        y_p = grp["SepsisLabel"].to_numpy()
        t_p = grp["ICULOS"].to_numpy()
        a_p = grp["active"].to_numpy()
        e_p = grp["event"].to_numpy()

        if np.any(y_p == 1):
            total_septic_patients += 1
            first_label_idx = int(np.argmax(y_p == 1))
            # In PhysioNet 2019, SepsisLabel=1 starts 6h before clinical onset
            t_onset = float(t_p[first_label_idx]) + 6.0
            alert_idxs = np.flatnonzero((e_p == 1) & (t_p <= t_onset))
            if len(alert_idxs) > 0:
                caught_septic_patients += 1
                lead_times.append(t_onset - float(t_p[int(alert_idxs[0])]))
        else:
            nonseptic_hours += len(grp)
            nonseptic_alert_events += int(np.sum(e_p))
            nonseptic_alert_hours += int(np.sum(a_p))

    nonseptic_pt_days = max(nonseptic_hours / 24.0, 1e-9)
    fa_events_per_day = nonseptic_alert_events / nonseptic_pt_days
    fa_hours_per_day = nonseptic_alert_hours / nonseptic_pt_days
    pt_sens = (caught_septic_patients / total_septic_patients) if total_septic_patients > 0 else 0.0

    if len(lead_times) > 0:
        lt_arr = np.asarray(lead_times, dtype=np.float64)
        lt_med = float(np.median(lt_arr))
        lt_q25 = float(np.percentile(lt_arr, 25))
        lt_q75 = float(np.percentile(lt_arr, 75))
        pct_ge_6h = float(np.mean(lt_arr >= 6.0))
    else:
        lt_med = lt_q25 = lt_q75 = pct_ge_6h = 0.0

    return {
        "physionet_utility": round(float(utility), 4),
        "patient_sensitivity": round(float(pt_sens), 4),
        "septic_patients_total": int(total_septic_patients),
        "septic_patients_caught": int(caught_septic_patients),
        "median_lead_time_h": round(lt_med, 2),
        "lead_time_q25_h": round(lt_q25, 2),
        "lead_time_q75_h": round(lt_q75, 2),
        "pct_caught_ge_6h_early": round(pct_ge_6h, 4),
        "false_alarm_events_per_patient_day": round(float(fa_events_per_day), 4),
        "false_alarm_hours_per_patient_day": round(float(fa_hours_per_day), 4),
    }


def _discover_model_slugs(reports_dir: Path) -> List[str]:
    slugs: List[str] = []
    for p in sorted(reports_dir.glob("predictions_*_val.parquet")):
        slug = p.stem[len("predictions_") : -len("_val")]
        if (reports_dir / f"predictions_{slug}_test.parquet").exists():
            slugs.append(slug)
    return slugs


def _plot_calibration_and_utility(
    model_name: str,
    y_test: np.ndarray,
    cal_probs: Dict[str, np.ndarray],
    cal_summary: Dict[str, Any],
    save_path: Path,
    dpi: int = 300,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=dpi)

    # Left: Reliability diagram
    ax = axes[0]
    colors = {"uncalibrated": "#EF4444", "platt": "#0284C7", "isotonic": "#10B981"}
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Perfectly calibrated")
    for cname, probs in cal_probs.items():
        if len(np.unique(y_test)) >= 2:
            fp, mp = calibration_curve(y_test, np.clip(probs, 0.0, 1.0), n_bins=10, strategy="quantile")
            brier = cal_summary[cname]["brier_test"]
            ece = cal_summary[cname]["ece_test"]
            ax.plot(mp, fp, marker="o", lw=2.0, color=colors.get(cname, "#334155"), label=f"{cname} (B={brier:.4f}, ECE={ece:.4f})")
    ax.set_xlabel("Mean Predicted Probability", fontweight="bold")
    ax.set_ylabel("Observed Sepsis Fraction", fontweight="bold")
    ax.set_title(f"Reliability Curve — {model_name}", fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Right: Utility by calibration x threshold strategy
    ax2 = axes[1]
    strategies = ["f1_optimal", "max_utility", "recall_at_90_sens"]
    x = np.arange(len(strategies))
    width = 0.25
    for i, cname in enumerate(["uncalibrated", "platt", "isotonic"]):
        if cname not in cal_summary:
            continue
        vals = [
            cal_summary[cname]["strategies"][s]["PhysioNet_Utility"] or 0.0
            for s in strategies
        ]
        bars = ax2.bar(x + (i - 1) * width, vals, width, label=cname, color=colors[cname], edgecolor="black", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + (0.01 if v >= 0 else -0.04), f"{v:.3f}", ha="center", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["F1 Optimal", "Max Utility", "90% Sens"], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Official PhysioNet Utility", fontweight="bold")
    ax2.set_title(f"Utility by Calibration × Threshold — {model_name}", fontweight="bold")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.4, axis="y")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_false_alarm_pareto(
    model_name: str,
    policy_rows: List[Dict[str, Any]],
    save_path: Path,
    dpi: int = 300,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=dpi)
    cooldowns = sorted({r["cooldown_hours"] for r in policy_rows})
    cmap = {0: "#EF4444", 3: "#F59E0B", 6: "#0284C7", 12: "#10B981"}

    for c in cooldowns:
        sub = [r for r in policy_rows if r["cooldown_hours"] == c]
        sub.sort(key=lambda r: r["persistence_k"])
        xs = [r["false_alarm_events_per_patient_day"] for r in sub]
        ys = [r["patient_sensitivity"] for r in sub]
        ax.plot(xs, ys, marker="o", lw=2.0, markersize=7, color=cmap.get(c, "#334155"), label=f"Cooldown = {c}h")
        for r in sub:
            ax.annotate(
                f"k={r['persistence_k']} ({r['median_lead_time_h']:.1f}h)",
                (r["false_alarm_events_per_patient_day"], r["patient_sensitivity"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=7.5,
            )

    ax.set_xlabel("False Alarm Events per Non-Septic Patient-Day (lower is better)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Patient-Level Sepsis Sensitivity (higher is better)", fontsize=10.5, fontweight="bold")
    ax.set_title(f"Bedside Alarm Burden Trade-Off — {model_name}\n(Label: persistence k hours, median lead time before onset)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def run_alarm_policy_evaluation(
    reports_dir: Path,
    figures_dir: Path,
    slugs: Optional[List[str]] = None,
    persistence_grid: Optional[List[int]] = None,
    cooldown_grid: Optional[List[int]] = None,
    dpi: int = 300,
) -> Dict[str, Any]:
    persistence_grid = persistence_grid or [1, 2, 3, 4]
    cooldown_grid = cooldown_grid or [0, 3, 6, 12]
    chosen_slugs = slugs or _discover_model_slugs(reports_dir)

    if not chosen_slugs:
        raise FileNotFoundError(f"No predictions_*_{{val,test}}.parquet pairs found in {reports_dir}")

    all_results: Dict[str, Any] = {"models": {}}
    md_lines = [
        "# Idea 3 — Calibration, Utility Thresholding & False-Alarm Policy Results",
        "",
        "All calibrators, thresholds, and operating points are fit strictly on `val` and evaluated unchanged on `test`.",
        "",
        "## Calibration × Threshold Comparison (Raw Hourly Alarms, `k=1`)",
        "",
        "| Model | Calibration | Brier (test) | ECE (test) | Utility (F1) | Utility (MaxUtil) | Utility (90% Sens) |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: |",
    ]

    best_headline_slug = None
    best_headline_val_util = -1e9
    best_headline_payload = None

    for slug in chosen_slugs:
        vdf = pd.read_parquet(reports_dir / f"predictions_{slug}_val.parquet")
        tdf = pd.read_parquet(reports_dir / f"predictions_{slug}_test.parquet")
        yv = vdf["SepsisLabel"].to_numpy(dtype=np.int32)
        yt = tdf["SepsisLabel"].to_numpy(dtype=np.int32)
        pv_raw = vdf["prob"].to_numpy(dtype=np.float64)
        pt_raw = tdf["prob"].to_numpy(dtype=np.float64)

        has_val_both = len(np.unique(yv)) >= 2
        calibrators: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
            "uncalibrated": lambda p: np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
        }
        if has_val_both:
            calibrators["platt"] = fit_platt_calibrator(yv, pv_raw)
            calibrators["isotonic"] = fit_isotonic_calibrator(yv, pv_raw)

        cal_summary: Dict[str, Any] = {}
        cal_test_probs: Dict[str, np.ndarray] = {}
        cal_val_probs: Dict[str, np.ndarray] = {}

        best_cal_for_policy = "uncalibrated"
        best_val_brier = 1e9

        for cname, fn in calibrators.items():
            pv_c = np.asarray(fn(pv_raw), dtype=np.float64)
            pt_c = np.asarray(fn(pt_raw), dtype=np.float64)
            cal_val_probs[cname] = pv_c
            cal_test_probs[cname] = pt_c

            brier_v = brier_score_loss(yv, pv_c)
            brier_t = brier_score_loss(yt, pt_c)
            ece_t = compute_ece(yt, pt_c, n_bins=10)

            if brier_v < best_val_brier:
                best_val_brier = brier_v
                best_cal_for_policy = cname

            strat_out: Dict[str, Any] = {}
            for strat in ("f1_optimal", "max_utility", "recall_at_90_sens"):
                th, src = select_threshold(
                    yv,
                    pv_c,
                    strategy=strat,
                    allow_single_class_fallback=(not has_val_both),
                    patient_ids=vdf["patient_id"].to_numpy(),
                    times=vdf["ICULOS"].to_numpy(dtype=np.float32),
                )
                strat_out[strat] = compute_clinical_metrics(
                    yt,
                    pt_c,
                    model_name=f"{slug}_{cname}_{strat}",
                    threshold=th,
                    threshold_source=src,
                    patient_ids=tdf["patient_id"].to_numpy(),
                    times=tdf["ICULOS"].to_numpy(dtype=np.float32),
                )

            cal_summary[cname] = {
                "brier_val": round(float(brier_v), 6),
                "brier_test": round(float(brier_t), 6),
                "ece_test": round(float(ece_t), 6),
                "strategies": strat_out,
            }

            u_f1 = strat_out["f1_optimal"]["PhysioNet_Utility"]
            u_mu = strat_out["max_utility"]["PhysioNet_Utility"]
            u_r90 = strat_out["recall_at_90_sens"]["PhysioNet_Utility"]
            md_lines.append(
                f"| {slug} | {cname} | {brier_t:.4f} | {ece_t:.4f} | "
                f"{u_f1 if u_f1 is not None else 'n/a'} | {u_mu if u_mu is not None else 'n/a'} | {u_r90 if u_r90 is not None else 'n/a'} |"
            )

        # Bedside persistence x cooldown sweep on best-calibrated probs + val max_utility threshold
        pv_best = cal_val_probs[best_cal_for_policy]
        pt_best = cal_test_probs[best_cal_for_policy]
        th_policy, src_policy = select_threshold(
            yv,
            pv_best,
            strategy="max_utility",
            allow_single_class_fallback=(not has_val_both),
            patient_ids=vdf["patient_id"].to_numpy(),
            times=vdf["ICULOS"].to_numpy(dtype=np.float32),
        )

        policy_rows: List[Dict[str, Any]] = []
        for k in persistence_grid:
            for c in cooldown_grid:
                act_t, evt_t = apply_causal_alarm_policy(tdf, pt_best, th_policy, persistence_k=k, cooldown_hours=c)
                stats_t = compute_alarm_event_stats(tdf, act_t, evt_t)
                stats_t["persistence_k"] = int(k)
                stats_t["cooldown_hours"] = int(c)
                policy_rows.append(stats_t)

        # Pick headline model by validation max_utility (never test!)
        val_u_best = compute_physionet_utility(
            yv,
            (pv_best >= th_policy).astype(np.float64),
            patient_ids=vdf["patient_id"].to_numpy(),
            times=vdf["ICULOS"].to_numpy(dtype=np.float32),
            threshold=0.5,
        )
        if val_u_best > best_headline_val_util:
            best_headline_val_util = val_u_best
            best_headline_slug = slug
            best_headline_payload = (yt, cal_test_probs, cal_summary, policy_rows)

        all_results["models"][slug] = {
            "best_calibration_by_val_brier": best_cal_for_policy,
            "policy_threshold": round(float(th_policy), 6),
            "policy_threshold_source": src_policy,
            "calibration_comparison": cal_summary,
            "alarm_policy_sweep": policy_rows,
        }

    # Plot headline model
    if best_headline_slug is not None and best_headline_payload is not None:
        yt_h, cprobs_h, csum_h, prows_h = best_headline_payload
        _plot_calibration_and_utility(
            best_headline_slug,
            yt_h,
            cprobs_h,
            csum_h,
            figures_dir / "calibration_utility_comparison.png",
            dpi=dpi,
        )
        _plot_false_alarm_pareto(
            best_headline_slug,
            prows_h,
            figures_dir / "false_alarm_pareto.png",
            dpi=dpi,
        )
        all_results["headline_model"] = best_headline_slug

        md_lines.extend([
            "",
            f"## Bedside Alarm Policy Sweep — `{best_headline_slug}` (`{all_results['models'][best_headline_slug]['best_calibration_by_val_brier']}`)",
            "",
            "| k (persist) | Cooldown (h) | Utility | Pt. Sens | Caught ≥6h | Median Lead (IQR) | FA events/pt-day |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in prows_h:
            md_lines.append(
                f"| {r['persistence_k']} | {r['cooldown_hours']} | {r['physionet_utility']:.4f} | "
                f"{r['patient_sensitivity']:.4f} | {r['pct_caught_ge_6h_early']:.1%} | "
                f"{r['median_lead_time_h']:.1f}h ({r['lead_time_q25_h']:.1f}–{r['lead_time_q75_h']:.1f}) | "
                f"{r['false_alarm_events_per_patient_day']:.3f} |"
            )

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "alarm_policy_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (reports_dir / "alarm_policy_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info(f"Saved alarm policy results -> {reports_dir / 'alarm_policy_results.json'}")
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Idea 3: Calibration, Utility Thresholding & False-Alarm Control")
    parser.add_argument("--reports_dir", type=str, default="reports/full")
    parser.add_argument("--figures_dir", type=str, default=None)
    parser.add_argument("--slugs", nargs="+", default=None)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    rdir = Path(args.reports_dir)
    fdir = Path(args.figures_dir) if args.figures_dir else (rdir / "figures")
    run_alarm_policy_evaluation(reports_dir=rdir, figures_dir=fdir, slugs=args.slugs, dpi=args.dpi)


if __name__ == "__main__":
    main()
