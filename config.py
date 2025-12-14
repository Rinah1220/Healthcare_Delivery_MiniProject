from dataclasses import dataclass

@dataclass
class SimConfig:
    sim_hours: int = 8

    # Arrival rates (patients/hour)
    arrival_offpeak_per_hour: float = 18
    arrival_peak_per_hour: float = 30

    # Define peak window inside the simulation day (hours from start)
    # Example: peak from hour 2 to hour 6 within an 8-hour simulation
    peak_start_hour: float = 2
    peak_end_hour: float = 6

    # Routing
    p_need_test: float = 0.35

    # Priorities (higher priority = served first)
    # Distribution should sum to 1.0
    # 1 = Emergency, 2 = Urgent, 3 = Normal
    p_emergency: float = 0.10
    p_urgent: float = 0.30
    p_normal: float = 0.60

    # Resources
    n_reg: int = 1
    n_doctors: int = 2
    n_lab: int = 1
    n_pharm: int = 1

    # Service time settings (minutes) - simple & defendable
    reg_triangular = (2, 4, 7)       # min, mode, max
    consult_lognorm = (12, 0.35)     # base mean-ish (log), sigma
    test_normal = (18, 6)            # mean, sd (clamped)
    pharm_triangular = (2, 3, 6)     # min, mode, max
