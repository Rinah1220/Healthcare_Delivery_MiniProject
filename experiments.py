import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import SimConfig
from sim_core import HealthcareDeliverySim

def run_many(scenario_name: str, cfg: SimConfig, runs: int = 10, seed0: int = 1000):
    rows = []
    all_patients = []

    for i in range(runs):
        sim = HealthcareDeliverySim(cfg, seed=seed0 + i)
        stats = sim.run()
        dfp = stats["patient_df"].copy()
        dfp["scenario"] = scenario_name
        dfp["run"] = i
        all_patients.append(dfp)

        rows.append({
            "Scenario": scenario_name,
            "Run": i,
            "Patients Completed": stats["patients_completed"],
            "Avg Total Time (min)": stats.get("avg_total_time", 0),
            "Avg Total Wait (min)": stats.get("avg_wait_total", 0),
            "Avg Wait Reg": stats.get("avg_wait_reg", 0),
            "Avg Wait Consult": stats.get("avg_wait_cons", 0),
            "Avg Wait Test": stats.get("avg_wait_test", 0),
            "Avg Wait Pharm": stats.get("avg_wait_pharm", 0),
            "Util Reg": stats["util"]["reg"] * 100,
            "Util Doc": stats["util"]["doc"] * 100,
            "Util Lab": stats["util"]["lab"] * 100,
            "Util Pharm": stats["util"]["pharm"] * 100,
        })

    run_df = pd.DataFrame(rows)
    patient_df = pd.concat(all_patients, ignore_index=True) if all_patients else pd.DataFrame()
    return run_df, patient_df


def summarize_runs(run_df: pd.DataFrame):
    # mean + std for key metrics
    metric_cols = [
        "Patients Completed",
        "Avg Total Time (min)",
        "Avg Total Wait (min)",
        "Avg Wait Reg",
        "Avg Wait Consult",
        "Avg Wait Test",
        "Avg Wait Pharm",
        "Util Reg",
        "Util Doc",
        "Util Lab",
        "Util Pharm",
    ]

    summary = run_df.groupby("Scenario")[metric_cols].agg(["mean", "std"]).reset_index()
    # Flatten columns
    summary.columns = [" ".join([c for c in col if c]).strip() for col in summary.columns.values]
    return summary


def make_plots(summary_df: pd.DataFrame, patient_df: pd.DataFrame):
    # Plot 1: Avg Total Wait (mean) with error bars (std)
    scenarios = summary_df["Scenario"].tolist()
    mean_wait = summary_df["Avg Total Wait (min) mean"].values
    std_wait = summary_df["Avg Total Wait (min) std"].values

    fig = plt.figure(figsize=(10, 5))
    plt.bar(scenarios, mean_wait, yerr=std_wait, capsize=5)
    plt.ylabel("Minutes")
    plt.title("Average Total Waiting Time (Mean ± SD)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("fig_total_wait_mean_sd.png", dpi=300)
    plt.close(fig)

    # Plot 2: Utilization mean by resource
    fig = plt.figure(figsize=(10, 5))
    for col in ["Util Reg mean", "Util Doc mean", "Util Lab mean", "Util Pharm mean"]:
        plt.plot(scenarios, summary_df[col].values, marker="o", label=col.replace(" mean", ""))
    plt.ylabel("Utilization (%)")
    plt.title("Average Resource Utilization (Mean)")
    plt.xticks(rotation=15)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig_util_mean.png", dpi=300)
    plt.close(fig)

    # Plot 3: Waiting time by priority (boxplot-like via grouped stats)
    if not patient_df.empty:
        pr_stats = patient_df.groupby(["scenario", "priority_label"])["wait_total"].mean().reset_index()
        pivot = pr_stats.pivot(index="scenario", columns="priority_label", values="wait_total").fillna(0)

        fig = plt.figure(figsize=(10, 5))
        for col in pivot.columns:
            plt.plot(pivot.index, pivot[col].values, marker="o", label=col)
        plt.ylabel("Minutes")
        plt.title("Average Total Waiting Time by Priority (Mean)")
        plt.xticks(rotation=15)
        plt.legend()
        plt.tight_layout()
        plt.savefig("fig_wait_by_priority.png", dpi=300)
        plt.close(fig)


def main():
    runs = 10  # You can set 5–20. 10 is a good balance.

    # Scenario A: Baseline (peak/off-peak enabled)
    cfg_base = SimConfig(
        sim_hours=8,
        arrival_offpeak_per_hour=18,
        arrival_peak_per_hour=30,
        peak_start_hour=2,
        peak_end_hour=6,
        n_reg=1, n_doctors=2, n_lab=1, n_pharm=1
    )

    # Scenario B: Higher demand
    cfg_high = SimConfig(
        sim_hours=8,
        arrival_offpeak_per_hour=24,
        arrival_peak_per_hour=38,
        peak_start_hour=2,
        peak_end_hour=6,
        n_reg=1, n_doctors=2, n_lab=1, n_pharm=1
    )

    # Scenario C: Add 1 doctor
    cfg_doc = SimConfig(
        sim_hours=8,
        arrival_offpeak_per_hour=24,
        arrival_peak_per_hour=38,
        peak_start_hour=2,
        peak_end_hour=6,
        n_reg=1, n_doctors=3, n_lab=1, n_pharm=1
    )

    # Scenario D: Add 1 lab unit
    cfg_lab = SimConfig(
        sim_hours=8,
        arrival_offpeak_per_hour=24,
        arrival_peak_per_hour=38,
        peak_start_hour=2,
        peak_end_hour=6,
        n_reg=1, n_doctors=2, n_lab=2, n_pharm=1
    )

    all_runs = []
    all_patients = []

    for name, cfg in [
        ("Baseline (Peak/Off-peak)", cfg_base),
        ("Higher Demand (Peak/Off-peak)", cfg_high),
        ("Add 1 Doctor", cfg_doc),
        ("Add 1 Lab Unit", cfg_lab),
    ]:
        run_df, patient_df = run_many(name, cfg, runs=runs)
        all_runs.append(run_df)
        all_patients.append(patient_df)

    runs_df = pd.concat(all_runs, ignore_index=True)
    patients_df = pd.concat(all_patients, ignore_index=True)

    summary_df = summarize_runs(runs_df)

    runs_df.to_csv("runs_all.csv", index=False)
    summary_df.to_csv("summary_mean_sd.csv", index=False)
    patients_df.to_csv("patients_all.csv", index=False)

    make_plots(summary_df, patients_df)

    print("Done. Generated:")
    print("- runs_all.csv (all runs raw metrics)")
    print("- summary_mean_sd.csv (scenario mean±sd)")
    print("- patients_all.csv (per-patient data)")
    print("- fig_total_wait_mean_sd.png")
    print("- fig_util_mean.png")
    print("- fig_wait_by_priority.png")


if __name__ == "__main__":
    main()
