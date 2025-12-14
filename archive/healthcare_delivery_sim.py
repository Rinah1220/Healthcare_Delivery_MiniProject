"""
Healthcare Delivery Process Simulation (Discrete-Event Simulation)

Stages:
1) Registration (admin counter)
2) Consultation (doctor)
3) Diagnostic Test (lab / imaging) - optional probability
4) Pharmacy (counter)
5) Exit

Outputs:
- Summary table (CSV)
- 3+ graphs (PNG)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import heapq
from dataclasses import dataclass
from collections import defaultdict

np.random.seed(42)

# -----------------------------
# Data structures
# -----------------------------
@dataclass
class Patient:
    pid: int
    arrival_time: float
    needs_test: bool

    # timestamps for each stage
    reg_start: float = 0
    reg_end: float = 0
    cons_start: float = 0
    cons_end: float = 0
    test_start: float = 0
    test_end: float = 0
    pharm_start: float = 0
    pharm_end: float = 0

    def total_time(self):
        return self.pharm_end - self.arrival_time if self.pharm_end > 0 else 0

    def wait_registration(self):
        return self.reg_start - self.arrival_time if self.reg_start > 0 else 0

    def wait_consultation(self):
        return self.cons_start - self.reg_end if self.cons_start > 0 else 0

    def wait_test(self):
        if not self.needs_test:
            return 0
        return self.test_start - self.cons_end if self.test_start > 0 else 0

    def wait_pharmacy(self):
        last = self.test_end if self.needs_test else self.cons_end
        return self.pharm_start - last if self.pharm_start > 0 else 0


@dataclass
class Event:
    time: float
    etype: str
    patient: Patient

    def __lt__(self, other):
        return self.time < other.time


# -----------------------------
# Simulation
# -----------------------------
class HealthcareDeliverySim:
    def __init__(
        self,
        sim_hours=8,
        arrival_rate_per_hour=20,      # average arrivals per hour
        p_need_test=0.35,              # probability patient needs diagnostic test
        n_reg=1, n_doctors=2, n_lab=1, n_pharm=1
    ):
        self.sim_minutes = sim_hours * 60
        self.arrival_rate_per_min = arrival_rate_per_hour / 60.0
        self.p_need_test = p_need_test

        # resources
        self.n_reg = n_reg
        self.n_doctors = n_doctors
        self.n_lab = n_lab
        self.n_pharm = n_pharm

        self.av_reg = n_reg
        self.av_doc = n_doctors
        self.av_lab = n_lab
        self.av_pharm = n_pharm

        # queues
        self.q_reg = []
        self.q_cons = []
        self.q_test = []
        self.q_pharm = []

        # event queue
        self.events = []
        self.t = 0.0
        self.pid = 0

        # completed patients
        self.done = []

        # time-series metrics (every 10 minutes)
        self.metrics_queue = []
        self.metrics_util = []
        self.metric_step = 10
        self.next_metric_t = self.metric_step

        # busy tracking for utilization (time-weighted)
        self.last_t = 0.0
        self.busy_reg = 0.0
        self.busy_doc = 0.0
        self.busy_lab = 0.0
        self.busy_pharm = 0.0

    # -----------------------------
    # Random generators
    # -----------------------------
    def interarrival(self):
        # Exponential interarrival
        return np.random.exponential(1 / self.arrival_rate_per_min)

    def service_registration(self):
        # Triangular: (min, mode, max) in minutes
        return np.random.triangular(2, 4, 7)

    def service_consultation(self):
        # Lognormal-ish: realistic skew; mean around ~12-15
        return np.random.lognormal(mean=np.log(12), sigma=0.35)

    def service_test(self):
        # Normal with clamp
        x = np.random.normal(18, 6)
        return max(6, x)

    def service_pharmacy(self):
        return np.random.triangular(2, 3, 6)

    # -----------------------------
    # Event scheduling
    # -----------------------------
    def schedule(self, etype, when, patient):
        heapq.heappush(self.events, Event(when, etype, patient))

    def init(self):
        first_arrival = self.interarrival()
        p = Patient(pid=self.pid, arrival_time=first_arrival, needs_test=(np.random.rand() < self.p_need_test))
        self.pid += 1
        self.schedule("ARRIVAL", first_arrival, p)

    # -----------------------------
    # Utilization time-weighted update
    # -----------------------------
    def update_busy_time(self, new_t):
        dt = new_t - self.last_t
        if dt < 0:
            return

        # busy units = total - available
        self.busy_reg += (self.n_reg - self.av_reg) * dt
        self.busy_doc += (self.n_doctors - self.av_doc) * dt
        self.busy_lab += (self.n_lab - self.av_lab) * dt
        self.busy_pharm += (self.n_pharm - self.av_pharm) * dt

        self.last_t = new_t

    # -----------------------------
    # Metrics snapshot
    # -----------------------------
    def collect_metrics(self):
        self.metrics_queue.append({
            "time": self.t,
            "q_reg": len(self.q_reg),
            "q_cons": len(self.q_cons),
            "q_test": len(self.q_test),
            "q_pharm": len(self.q_pharm),
            "q_total": len(self.q_reg) + len(self.q_cons) + len(self.q_test) + len(self.q_pharm),
        })
        # instantaneous utilization
        self.metrics_util.append({
            "time": self.t,
            "util_reg": (self.n_reg - self.av_reg) / self.n_reg if self.n_reg else 0,
            "util_doc": (self.n_doctors - self.av_doc) / self.n_doctors if self.n_doctors else 0,
            "util_lab": (self.n_lab - self.av_lab) / self.n_lab if self.n_lab else 0,
            "util_pharm": (self.n_pharm - self.av_pharm) / self.n_pharm if self.n_pharm else 0,
        })

    # -----------------------------
    # Process logic: attempt to start services
    # -----------------------------
    def try_start_registration(self):
        while self.q_reg and self.av_reg > 0:
            p = self.q_reg.pop(0)
            self.av_reg -= 1
            p.reg_start = self.t
            s = self.service_registration()
            p.reg_end = self.t + s
            self.schedule("REG_DONE", p.reg_end, p)

    def try_start_consultation(self):
        while self.q_cons and self.av_doc > 0:
            p = self.q_cons.pop(0)
            self.av_doc -= 1
            p.cons_start = self.t
            s = self.service_consultation()
            p.cons_end = self.t + s
            self.schedule("CONS_DONE", p.cons_end, p)

    def try_start_test(self):
        while self.q_test and self.av_lab > 0:
            p = self.q_test.pop(0)
            self.av_lab -= 1
            p.test_start = self.t
            s = self.service_test()
            p.test_end = self.t + s
            self.schedule("TEST_DONE", p.test_end, p)

    def try_start_pharmacy(self):
        while self.q_pharm and self.av_pharm > 0:
            p = self.q_pharm.pop(0)
            self.av_pharm -= 1
            p.pharm_start = self.t
            s = self.service_pharmacy()
            p.pharm_end = self.t + s
            self.schedule("PHARM_DONE", p.pharm_end, p)

    # -----------------------------
    # Event handlers
    # -----------------------------
    def on_arrival(self, p: Patient):
        # schedule next arrival
        next_t = self.t + self.interarrival()
        if next_t <= self.sim_minutes:
            p2 = Patient(pid=self.pid, arrival_time=next_t, needs_test=(np.random.rand() < self.p_need_test))
            self.pid += 1
            self.schedule("ARRIVAL", next_t, p2)

        # join registration queue
        self.q_reg.append(p)
        self.try_start_registration()

    def on_reg_done(self, p: Patient):
        self.av_reg += 1
        # move to consultation queue
        self.q_cons.append(p)
        self.try_start_registration()
        self.try_start_consultation()

    def on_cons_done(self, p: Patient):
        self.av_doc += 1
        # route: test or pharmacy
        if p.needs_test:
            self.q_test.append(p)
            self.try_start_test()
        else:
            self.q_pharm.append(p)
            self.try_start_pharmacy()

        self.try_start_consultation()

    def on_test_done(self, p: Patient):
        self.av_lab += 1
        # after test -> pharmacy
        self.q_pharm.append(p)
        self.try_start_test()
        self.try_start_pharmacy()

    def on_pharm_done(self, p: Patient):
        self.av_pharm += 1
        self.done.append(p)
        self.try_start_pharmacy()

    # -----------------------------
    # Run simulation
    # -----------------------------
    def run(self):
        self.init()

        while self.events:
            ev = heapq.heappop(self.events)

            # stop if beyond simulation horizon (optional: allow system to drain; here we allow drain)
            # Update busy time before changing time
            self.update_busy_time(ev.time)
            self.t = ev.time

            # periodic metrics
            while self.t >= self.next_metric_t:
                self.collect_metrics()
                self.next_metric_t += self.metric_step

            # dispatch event
            if ev.etype == "ARRIVAL":
                self.on_arrival(ev.patient)
            elif ev.etype == "REG_DONE":
                self.on_reg_done(ev.patient)
            elif ev.etype == "CONS_DONE":
                self.on_cons_done(ev.patient)
            elif ev.etype == "TEST_DONE":
                self.on_test_done(ev.patient)
            elif ev.etype == "PHARM_DONE":
                self.on_pharm_done(ev.patient)

        # finalize utilization (time-weighted)
        total_time = max(self.last_t, 1e-9)
        util = {
            "reg": self.busy_reg / (self.n_reg * total_time) if self.n_reg else 0,
            "doc": self.busy_doc / (self.n_doctors * total_time) if self.n_doctors else 0,
            "lab": self.busy_lab / (self.n_lab * total_time) if self.n_lab else 0,
            "pharm": self.busy_pharm / (self.n_pharm * total_time) if self.n_pharm else 0,
        }

        return self.summary(util)

    def summary(self, util):
        df = pd.DataFrame([{
            "pid": p.pid,
            "needs_test": p.needs_test,
            "arrival": p.arrival_time,
            "wait_reg": p.wait_registration(),
            "wait_cons": p.wait_consultation(),
            "wait_test": p.wait_test(),
            "wait_pharm": p.wait_pharmacy(),
            "total_time": p.total_time()
        } for p in self.done])

        # if no patients finished
        if df.empty:
            return {
                "patients_completed": 0,
                "avg_total_time": 0,
                "avg_wait_total": 0,
                "avg_wait_reg": 0,
                "avg_wait_cons": 0,
                "avg_wait_test": 0,
                "avg_wait_pharm": 0,
                "util": util,
                "patient_df": df
            }

        df["wait_total"] = df["wait_reg"] + df["wait_cons"] + df["wait_test"] + df["wait_pharm"]

        stats = {
            "patients_completed": int(df.shape[0]),
            "avg_total_time": float(df["total_time"].mean()),
            "avg_wait_total": float(df["wait_total"].mean()),
            "avg_wait_reg": float(df["wait_reg"].mean()),
            "avg_wait_cons": float(df["wait_cons"].mean()),
            "avg_wait_test": float(df["wait_test"].mean()),
            "avg_wait_pharm": float(df["wait_pharm"].mean()),
            "util": util,
            "patient_df": df
        }
        return stats


def run_scenarios():
    scenarios = [
        ("Baseline", dict(sim_hours=8, arrival_rate_per_hour=20, p_need_test=0.35, n_reg=1, n_doctors=2, n_lab=1, n_pharm=1)),
        ("Higher Load", dict(sim_hours=8, arrival_rate_per_hour=30, p_need_test=0.35, n_reg=1, n_doctors=2, n_lab=1, n_pharm=1)),
        ("Add 1 Doctor", dict(sim_hours=8, arrival_rate_per_hour=30, p_need_test=0.35, n_reg=1, n_doctors=3, n_lab=1, n_pharm=1)),
        ("Add 1 Lab Unit", dict(sim_hours=8, arrival_rate_per_hour=30, p_need_test=0.35, n_reg=1, n_doctors=2, n_lab=2, n_pharm=1)),
    ]

    results = []
    queue_series = {}

    for name, params in scenarios:
        sim = HealthcareDeliverySim(**params)
        stats = sim.run()

        results.append({
            "Scenario": name,
            "Patients Completed": stats["patients_completed"],
            "Avg Total Time (min)": round(stats["avg_total_time"], 2),
            "Avg Total Wait (min)": round(stats["avg_wait_total"], 2),
            "Avg Wait Reg": round(stats["avg_wait_reg"], 2),
            "Avg Wait Consult": round(stats["avg_wait_cons"], 2),
            "Avg Wait Test": round(stats["avg_wait_test"], 2),
            "Avg Wait Pharm": round(stats["avg_wait_pharm"], 2),
            "Util Reg": round(stats["util"]["reg"]*100, 1),
            "Util Doc": round(stats["util"]["doc"]*100, 1),
            "Util Lab": round(stats["util"]["lab"]*100, 1),
            "Util Pharm": round(stats["util"]["pharm"]*100, 1),
        })

        queue_series[name] = pd.DataFrame(sim.metrics_queue)

    res_df = pd.DataFrame(results)
    res_df.to_csv("mini_project_summary.csv", index=False)

    # -----------------------------
    # Visualizations (3+)
    # -----------------------------
    # Plot 1: Avg Wait by stage (bar chart)
    fig = plt.figure(figsize=(10, 5))
    x = np.arange(len(res_df))
    width = 0.2
    plt.bar(x - 1.5*width, res_df["Avg Wait Reg"], width, label="Registration")
    plt.bar(x - 0.5*width, res_df["Avg Wait Consult"], width, label="Consultation")
    plt.bar(x + 0.5*width, res_df["Avg Wait Test"], width, label="Diagnostics")
    plt.bar(x + 1.5*width, res_df["Avg Wait Pharm"], width, label="Pharmacy")
    plt.xticks(x, res_df["Scenario"], rotation=15)
    plt.ylabel("Average Waiting Time (min)")
    plt.title("Average Waiting Time by Stage (Scenario Comparison)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig_wait_by_stage.png", dpi=300)
    plt.close(fig)

    # Plot 2: Utilization comparison
    fig = plt.figure(figsize=(10, 5))
    util_cols = ["Util Reg", "Util Doc", "Util Lab", "Util Pharm"]
    for col in util_cols:
        plt.plot(res_df["Scenario"], res_df[col], marker="o", label=col.replace("Util ", ""))
    plt.ylabel("Utilization (%)")
    plt.title("Resource Utilization by Scenario")
    plt.xticks(rotation=15)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig_utilization.png", dpi=300)
    plt.close(fig)

    # Plot 3: Total wait + total time comparison
    fig = plt.figure(figsize=(10, 5))
    plt.bar(res_df["Scenario"], res_df["Avg Total Wait (min)"], label="Avg Total Wait")
    plt.plot(res_df["Scenario"], res_df["Avg Total Time (min)"], marker="o", label="Avg Total Time")
    plt.ylabel("Minutes")
    plt.title("Total Wait vs Total Time")
    plt.xticks(rotation=15)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig_total_wait_time.png", dpi=300)
    plt.close(fig)

    # Plot 4: Queue over time (Higher Load scenario)
    if "Higher Load" in queue_series:
        dfq = queue_series["Higher Load"]
        fig = plt.figure(figsize=(10, 5))
        plt.plot(dfq["time"]/60, dfq["q_total"], marker="o")
        plt.xlabel("Time (hours)")
        plt.ylabel("Total Queue Length")
        plt.title("Queue Length Over Time (Higher Load Scenario)")
        plt.tight_layout()
        plt.savefig("fig_queue_over_time.png", dpi=300)
        plt.close(fig)

    print("Done. Files generated:")
    print("- mini_project_summary.csv")
    print("- fig_wait_by_stage.png")
    print("- fig_utilization.png")
    print("- fig_total_wait_time.png")
    print("- fig_queue_over_time.png")


if __name__ == "__main__":
    run_scenarios()
