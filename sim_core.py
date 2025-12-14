import numpy as np
import pandas as pd
import heapq
from dataclasses import dataclass
from collections import defaultdict
from config import SimConfig

np.random.seed(42)

# -----------------------------
# Data structures
# -----------------------------
@dataclass
class Patient:
    pid: int
    arrival_time: float
    priority: int         # 1=Emergency, 2=Urgent, 3=Normal
    needs_test: bool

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
# Priority queue helper (stable)
# -----------------------------
# We want priority-based service but stable order within same priority.
# Use (priority, order) keys in queue.
class PriorityQueue:
    def __init__(self):
        self._q = []
        self._counter = 0

    def push(self, patient: Patient):
        heapq.heappush(self._q, (patient.priority, self._counter, patient))
        self._counter += 1

    def pop(self):
        return heapq.heappop(self._q)[2]

    def __len__(self):
        return len(self._q)

    def empty(self):
        return len(self._q) == 0


# -----------------------------
# Simulation
# -----------------------------
class HealthcareDeliverySim:
    def __init__(self, cfg: SimConfig, seed: int = 42):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

        self.sim_minutes = cfg.sim_hours * 60

        # resources
        self.n_reg = cfg.n_reg
        self.n_doctors = cfg.n_doctors
        self.n_lab = cfg.n_lab
        self.n_pharm = cfg.n_pharm

        self.av_reg = cfg.n_reg
        self.av_doc = cfg.n_doctors
        self.av_lab = cfg.n_lab
        self.av_pharm = cfg.n_pharm

        # queues
        # registration is FCFS (simple, realistic)
        self.q_reg = []
        # priority queues for doctor & lab & pharmacy (healthcare realism)
        self.q_cons = PriorityQueue()
        self.q_test = PriorityQueue()
        self.q_pharm = PriorityQueue()

        # event queue
        self.events = []
        self.t = 0.0
        self.pid = 0

        # completed
        self.done = []

        # time-series metrics
        self.metrics_queue = []
        self.metrics_util = []
        self.metric_step = 10
        self.next_metric_t = self.metric_step

        # utilization tracking (time-weighted)
        self.last_t = 0.0
        self.busy_reg = 0.0
        self.busy_doc = 0.0
        self.busy_lab = 0.0
        self.busy_pharm = 0.0

    # -----------------------------
    # Arrival rate with peak/off-peak
    # -----------------------------
    def arrival_rate_per_min(self, t_min: float) -> float:
        hour = t_min / 60.0
        if self.cfg.peak_start_hour <= hour < self.cfg.peak_end_hour:
            return self.cfg.arrival_peak_per_hour / 60.0
        return self.cfg.arrival_offpeak_per_hour / 60.0

    def interarrival(self, t_min: float) -> float:
        rate = self.arrival_rate_per_min(t_min)
        # Avoid division by zero
        rate = max(rate, 1e-9)
        return self.rng.exponential(1 / rate)

    # -----------------------------
    # Priority generation
    # -----------------------------
    def gen_priority(self) -> int:
        r = self.rng.random()
        if r < self.cfg.p_emergency:
            return 1
        if r < self.cfg.p_emergency + self.cfg.p_urgent:
            return 2
        return 3

    def gen_needs_test(self) -> bool:
        return self.rng.random() < self.cfg.p_need_test

    # -----------------------------
    # Service times (simple, defendable)
    # -----------------------------
    def service_registration(self) -> float:
        a, m, b = self.cfg.reg_triangular
        return self.rng.triangular(a, m, b)

    def service_consultation(self) -> float:
        base, sigma = self.cfg.consult_lognorm
        return self.rng.lognormal(mean=np.log(base), sigma=sigma)

    def service_test(self) -> float:
        mu, sd = self.cfg.test_normal
        x = self.rng.normal(mu, sd)
        return max(6, x)

    def service_pharmacy(self) -> float:
        a, m, b = self.cfg.pharm_triangular
        return self.rng.triangular(a, m, b)

    # -----------------------------
    # Events
    # -----------------------------
    def schedule(self, etype, when, patient):
        heapq.heappush(self.events, Event(when, etype, patient))

    def init(self):
        first_arrival = self.interarrival(0)
        p = Patient(
            pid=self.pid,
            arrival_time=first_arrival,
            priority=self.gen_priority(),
            needs_test=self.gen_needs_test(),
        )
        self.pid += 1
        self.schedule("ARRIVAL", first_arrival, p)

    def update_busy_time(self, new_t):
        dt = new_t - self.last_t
        if dt < 0:
            return
        self.busy_reg += (self.n_reg - self.av_reg) * dt
        self.busy_doc += (self.n_doctors - self.av_doc) * dt
        self.busy_lab += (self.n_lab - self.av_lab) * dt
        self.busy_pharm += (self.n_pharm - self.av_pharm) * dt
        self.last_t = new_t

    def collect_metrics(self):
        self.metrics_queue.append({
            "time": self.t,
            "q_reg": len(self.q_reg),
            "q_cons": len(self.q_cons),
            "q_test": len(self.q_test),
            "q_pharm": len(self.q_pharm),
            "q_total": len(self.q_reg) + len(self.q_cons) + len(self.q_test) + len(self.q_pharm),
        })
        self.metrics_util.append({
            "time": self.t,
            "util_reg": (self.n_reg - self.av_reg) / self.n_reg if self.n_reg else 0,
            "util_doc": (self.n_doctors - self.av_doc) / self.n_doctors if self.n_doctors else 0,
            "util_lab": (self.n_lab - self.av_lab) / self.n_lab if self.n_lab else 0,
            "util_pharm": (self.n_pharm - self.av_pharm) / self.n_pharm if self.n_pharm else 0,
        })

    # -----------------------------
    # Start service attempts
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
        while len(self.q_cons) > 0 and self.av_doc > 0:
            p = self.q_cons.pop()
            self.av_doc -= 1
            p.cons_start = self.t
            s = self.service_consultation()
            p.cons_end = self.t + s
            self.schedule("CONS_DONE", p.cons_end, p)

    def try_start_test(self):
        while len(self.q_test) > 0 and self.av_lab > 0:
            p = self.q_test.pop()
            self.av_lab -= 1
            p.test_start = self.t
            s = self.service_test()
            p.test_end = self.t + s
            self.schedule("TEST_DONE", p.test_end, p)

    def try_start_pharmacy(self):
        while len(self.q_pharm) > 0 and self.av_pharm > 0:
            p = self.q_pharm.pop()
            self.av_pharm -= 1
            p.pharm_start = self.t
            s = self.service_pharmacy()
            p.pharm_end = self.t + s
            self.schedule("PHARM_DONE", p.pharm_end, p)

    # -----------------------------
    # Handlers
    # -----------------------------
    def on_arrival(self, p: Patient):
        # schedule next arrival
        next_t = self.t + self.interarrival(self.t)
        if next_t <= self.sim_minutes:
            p2 = Patient(
                pid=self.pid,
                arrival_time=next_t,
                priority=self.gen_priority(),
                needs_test=self.gen_needs_test(),
            )
            self.pid += 1
            self.schedule("ARRIVAL", next_t, p2)

        self.q_reg.append(p)
        self.try_start_registration()

    def on_reg_done(self, p: Patient):
        self.av_reg += 1
        self.q_cons.push(p)
        self.try_start_registration()
        self.try_start_consultation()

    def on_cons_done(self, p: Patient):
        self.av_doc += 1
        if p.needs_test:
            self.q_test.push(p)
            self.try_start_test()
        else:
            self.q_pharm.push(p)
            self.try_start_pharmacy()
        self.try_start_consultation()

    def on_test_done(self, p: Patient):
        self.av_lab += 1
        self.q_pharm.push(p)
        self.try_start_test()
        self.try_start_pharmacy()

    def on_pharm_done(self, p: Patient):
        self.av_pharm += 1
        self.done.append(p)
        self.try_start_pharmacy()

    # -----------------------------
    # Run
    # -----------------------------
    def run(self):
        self.init()

        while self.events:
            ev = heapq.heappop(self.events)
            self.update_busy_time(ev.time)
            self.t = ev.time

            while self.t >= self.next_metric_t:
                self.collect_metrics()
                self.next_metric_t += self.metric_step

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
            "priority": p.priority,
            "needs_test": p.needs_test,
            "arrival": p.arrival_time,
            "wait_reg": p.wait_registration(),
            "wait_cons": p.wait_consultation(),
            "wait_test": p.wait_test(),
            "wait_pharm": p.wait_pharmacy(),
            "total_time": p.total_time()
        } for p in self.done])

        if df.empty:
            return {"patients_completed": 0, "util": util, "patient_df": df}

        df["wait_total"] = df["wait_reg"] + df["wait_cons"] + df["wait_test"] + df["wait_pharm"]

        # priority labels for reporting
        pr_map = {1: "Emergency", 2: "Urgent", 3: "Normal"}
        df["priority_label"] = df["priority"].map(pr_map)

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
