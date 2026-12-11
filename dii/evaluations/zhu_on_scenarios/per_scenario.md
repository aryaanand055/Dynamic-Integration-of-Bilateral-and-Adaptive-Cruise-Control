# Zhu measures on the 11 repo scenarios (current code 5fa0785, run 22 Nov 2026)

Each evaluated follower in each scenario = one event (120 events per controller). Human reference = repo default IDM human model (s0 = 2 m, T = 1.5 s) on the same scenario.

| Scenario | IDM_default TTC<5s / jerk | ACC TTC<5s / jerk | BCC TTC<5s / jerk | ACC+BCC TTC<5s / jerk | TD3_57 TTC<5s / jerk | TD3_67 TTC<5s / jerk |
|---|---|---|---|---|---|---|
| steady_cruise_15 | 0% / 0.11 | 0% / 0.00 | 0% / 0.00 | 0% / 0.00 | 0% / 0.00 | 0% / 0.00 |
| urban_stop_and_go | 14% / 0.13 | 100% / 0.67 | 64% / 0.25 | 100% / 0.30 | 86% / 0.44 | 57% / 0.73 |
| full_stop_standstill_hold | 100% / 0.14 | 100% / 0.23 | 100% / 0.16 | 100% / 0.19 | 100% / 0.32 | 100% / 0.43 |
| lead_emergency_braking | 93% / 0.22 | 100% / 0.25 | 100% / 0.19 | 100% / 0.24 | 100% / 0.35 | 100% / 0.56 |
| sinusoidal_string_stability | 0% / 0.08 | 14% / 0.59 | 0% / 0.31 | 0% / 0.49 | 0% / 0.58 | 0% / 1.28 |
| three_car_trailing_halt | 0% / 0.12 | 0% / 0.00 | 0% / 0.12 | 0% / 0.11 | 0% / 0.19 | 0% / 1.82 |
| three_car_lead_stop | 100% / 0.33 | 100% / 0.33 | 100% / 0.33 | 100% / 0.33 | 100% / 0.32 | 100% / 0.49 |
| aggressive_rear_tailgater | 0% / 0.13 | 0% / 0.00 | 0% / 0.10 | 0% / 0.05 | 0% / 0.03 | 0% / 0.31 |
| internal_car3_emergency_brake | 0% / 0.11 | 92% / 0.22 | 92% / 0.18 | 92% / 0.20 | 92% / 0.33 | 92% / 0.56 |
| mixed_heterogeneous_traffic | 0% / 0.10 | 0% / 0.08 | 0% / 0.11 | 0% / 0.12 | 0% / 0.08 | 0% / 1.65 |
| highway_empirical_highd | 0% / 0.10 | 0% / 0.31 | 0% / 0.14 | 0% / 0.22 | 0% / 0.16 | 0% / 1.14 |
