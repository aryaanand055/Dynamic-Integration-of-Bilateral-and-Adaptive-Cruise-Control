# Dynamic Integration of Bilateral and Adaptive Cruise Control with Multi-Agent Reinforcement Learning

A high-fidelity traffic simulation and control engineering framework comparing classical **Adaptive Cruise Control (ACC)**, **Bilateral Cruise Control (BCC)**, **Dynamic ACC+BCC Integration**, calibrated **Intelligent Driver Model (IDM)** human baselines, and a decentralized **Twin Delayed Deep Deterministic Policy Gradient (TD3)** neural network controller for autonomous vehicle platoons.

---

## 1. Research Publication Context & Framework Lineage

This software repository is the next-generation autonomous learning extension to the peer-reviewed research paper:

> **Dynamic Integration of Bilateral and Adaptive Cruise Control for Intuitive Vehicle Behavior and Congestion Mitigations**  
> *Symposium on International Automotive Technology (SIAT), January 2026*  
> **DOI:** [10.4271/2026-26-0037](https://doi.org/10.4271/2026-26-0037)  
> *Published by SAE International*

### Background: Classical Integration via the Dynamic Integration Factor ($iF$)
In the foundational research paper, classical Adaptive Cruise Control (ACC) and Bilateral Cruise Control (BCC) were synthesized using a continuous physical integration factor $iF \in [0, 1]$ computed from the 3-car kinematic safety envelope $X$:
$$a = k_d (s_{\text{front}} - s_{\text{des}}) + iF \cdot k_d (s_{\text{des}} - s_{\text{rear}}) + k_v (v_{\text{lead}} - v_{\text{ego}}) + iF \cdot k_v (v_{\text{rear}} - v_{\text{ego}})$$
* **When $iF = 0$**: The controller gracefully decouples into pure forward ACC, preventing trailing vehicle slowdowns or halts from causing forward gap ballooning and cut-in vulnerability.
* **When $iF = 1$**: The controller operates as full bilateral BCC, damping downstream string shockwaves across the multi-vehicle platoon lattice.

### The Extension: Decentralized Deep Reinforcement Learning
While the analytical integration factor ($iF$) successfully demonstrated congestion mitigation and rear-disturbance attenuation, classical linear gain models ($k_d, k_v, k_c$) remain constrained by:
1. **Fixed Gain Heuristics**: Inability to dynamically adjust control stiffness across wide operational ranges (e.g. from 90 km/h highway cruising down to zero-velocity stop-and-go queue packing).
2. **Lack of Predictive Adaptation**: Classical PID-style gains react only to instantaneous state errors rather than learning long-horizon optimal policies.
3. **Standstill Discontinuities**: Requiring programmatic rule-based heuristic overrides for drive-off launching and auto-hold braking. (The RL controller below reduces but does not remove these: it still uses a rule-based standstill hold and low-speed taper, see Section 5.2.1.)

This repository extends the published work by replacing static gain equations with a **Decentralized Multi-Agent Twin Delayed Deep Deterministic Policy Gradient (TD3)** neural network controller. The RL agent outputs a continuous longitudinal acceleration command while car-following. That command is **not applied raw**: `simulation/rl_city.py` wraps the policy in a rule-based supervisory layer (free-cruise state machine, command deadzone and low-pass filter, jerk limiting, low-speed taper and standstill hold, and an emergency-braking (AEB) floor under degraded perception; see [Section 5.2.1](#521-supervisory-safety-layer-around-the-rl-policy)). The ACC, BCC and ACC+BCC baselines currently run **without** this layer, so RL-vs-baseline comparisons in Section 7 compare "policy + supervisor" against bare classical control laws.

---

## 2. Project Directory Structure

The codebase is organized into modular packages:

```text
Dynamic-Integration-of-Bilateral-and-Adaptive-Cruise-Control/
│
├── simulation/             # Physics engine, circular track geometry, and vehicle kinematics
│   ├── __init__.py
│   ├── car.py             # Physical vehicle dynamics, rolling resistance & aerodynamic drag
│   ├── road.py            # Circular highway boundary definitions
│   ├── city.py            # Simulation manager for ACC, BCC, ACC+BCC, and perception delay/noise
│   ├── supervisor.py      # Finite-State Machine (FSM) supervisor: FREE_CRUISE vs CAR_FOLLOWING
│   ├── rl_city.py         # RL actuation inside a supervisory layer (FSM, command filter, jerk limit, standstill hold, AEB)
│   └── config.py          # Centralized path discovery and default simulation constants
│
├── env/                    # Reinforcement Learning Gym environment
│   ├── __init__.py
│   └── accel_traffic_env.py # Decentralized multi-agent VecEnv with 8 modular reward groups (24 sub-terms) & SBDR engine
│
├── gui/                    # Graphical user interfaces & live visualization
│   ├── __init__.py
│   ├── control_window.py  # Base Tkinter control dashboard with sensor perception controls
│   ├── rl_control_window.py # 4-model engineering dashboard with live telemetry & 11-scenario treeview
│   ├── transportation_painter.py # Multi-lane canvas renderer with human/erratic vehicle colors
│   └── video_recorder.py  # Headless and GUI canvas video recorder
│
├── training/               # Policy training pipelines & callbacks
│   ├── __init__.py
│   └── train_td3_accel.py # TD3 training script with analytical equilibrium calibration & live telemetry
│
├── evaluation/             # Benchmarks, headless simulations, and analytics
│   ├── __init__.py
│   ├── cut_in_metrics.py         # Kinematic X-factor cut-in vulnerability quantification suite
│   ├── driver_intuitiveness.py   # Driver Intuitiveness Index (DII) & IDM human similarity suite
│   ├── evaluate_all_scenarios.py # Official 11 curated operational benchmark scenarios harness
│   ├── evaluate_analytics.py     # Trajectory rollout metrics and analytics plotting
│   ├── run_headless.py           # Multi-model 4-way headless comparison runner
│   └── get_energy.py             # Quantitative kWh traction energy consumption analysis
│
├── tests/                  # Verification and diagnostic test suites (48 unittest cases + plotting/diagnostic scripts)
│   ├── __init__.py
│   ├── test_supervisory_fsm.py                 # FSM supervisor, hysteresis, open-road cruise & 6D/7D tests
│   ├── test_scenario_domain_randomization.py   # SBDR 11 archetypes, cut-in/out & tailgater tests
│   ├── test_cut_in_metrics.py                  # X-factor and cut-in metric unit tests
│   ├── test_sensor_delay_and_highway_scenario.py # Perception delay, sensor noise & Scenario 11 tests
│   ├── test_gui_intuitiveness.py               # GUI Treeview, criteria checks & live HUD tiles tests
│   ├── test_reckless_driver_color.py           # Human car color coding & scenario initialization tests
│   ├── test_driver_intuitiveness.py            # DII 5-pillar mathematical unit tests
│   ├── test_stop_and_resume.py                 # 15-vehicle stop-and-resume test (RL policy + supervisory layer)
│   ├── test_leader_stop_plot.py                # Emergency braking and shockwave propagation test
│   └── test_diagnostics.py                     # Rapid scenario sanity checks across speed presets
│
├── tools/                  # Developer utilities and telemetry loggers
│   ├── __init__.py
│   └── log_reward_breakdown.py   # Generates detailed 24-reward runtime logs & CSV telemetry
│
├── data/                   # Real-world and synthetic driving cycle profiles
│   ├── highway_traffic.csv # highD / NGSIM real-world highway empirical speed profile (60s)
│   ├── data.csv            # Urban stop-and-go speed disturbance profile
│   ├── data1.csv           # Highway speed drop and recovery profile
│   └── data2.csv           # Follower disturbance cycle profile
│
├── docs/                   # Formal technical specifications and experiment logs
│   ├── l_training_log.md         # Comprehensive history of all 23 training phases and metrics
│   ├── reward_functions_log.md   # Mathematical specification of all 24 reward components
│   ├── track_A_report.md / track_B_report.md # Candidate comparisons for the 6-D and 9-D champions
│   ├── readme_results.md         # Machine-generated results tables (scripts/generate_readme_results.py)
│   ├── readme_results.json       # Raw numbers behind readme_results.md
│   └── INSTRUCTIONS.md           # Operational instructions and setup guide
│
├── logs/                   # Execution logs, benchmark dumps, and telemetry datasets
│   ├── driver_intuitiveness.json # Full 11-scenario DII and cut-in benchmark results
│   ├── idm_comparison.json       # Pairwise IDM human similarity and Wasserstein-1 distances
│   ├── reward_breakdown_log.txt  # Human-readable step-by-step reward runtime log
│   └── reward_telemetry.csv      # Complete 3,000+ sample CSV telemetry dataset
│
├── plots/                  # Figures regenerated by scripts/generate_readme_results.py (see Section 7)
│   ├── *_track_a.png             # Figures for Track A (models/TD3_74_T12.zip, 6-D obs)
│   ├── *_track_b.png             # Figures for Track B (models/TD3_76_T3.zip, 9-D obs)
│   ├── cut_in_vulnerability.png  # Peak s_f/X ratio and CIVI_X across all 11 scenarios (Track B copy)
│   ├── dii_comparison.png        # Per-scenario DII and component breakdown (Track B copy)
│   ├── idm_comparison.png        # Acceleration RMSE vs. both IDM references (Track B copy)
│   ├── leader_stop_restart_comparison.png # Leader stop / restart, 4 controllers (Track B copy)
│   ├── simulation_results.png    # 4-controller headless run on data.csv (Track B copy)
│   ├── energy_consumption.png    # Energy of the same headless run (Track B copy)
│   └── analytics_plot.png        # Training-env rollout analytics (Track A copy; 6-D only)
│
├── models/                 # Saved policy checkpoints (TD3_<run>.zip + _vecnormalize.pkl, benchmark JSONs)
│   ├── TD3_74_T12.zip            # Track A champion (6-D observation)
│   └── TD3_76_T3.zip             # Track B champion (9-D observation)
│
├── scripts/                # Benchmark utilities
│   ├── generate_readme_results.py # Regenerates every Section 7 table and every plots/ figure
│   ├── benchmark_td3_69.py        # NGSIM 403-event + 11-scenario benchmark of one checkpoint
│   └── evaluate_sensor_robustness.py # Delay/noise sweep of one checkpoint
│
├── td3_accel_agent.zip     # Default policy used by main.py / GUI (a copy of models/TD3_76_T3.zip)
├── td3_accel_agent_vecnormalize.pkl # Its VecNormalize statistics (reward normalization only; obs are not normalized)
│
├── main.py                 # Single unified CLI / GUI entrypoint
├── requirements.txt        # Pinned Python package dependencies
└── README.md               # Project documentation
```

---

## 3. Installation & Dependencies

Ensure you have Python 3.10+ installed. Install all verified dependencies:

```bash
pip install -r requirements.txt
```

Key dependencies:
* `stable-baselines3>=2.3.0` & `gymnasium>=1.0.0` (Reinforcement Learning)
* `torch>=2.0.0` (Neural Network Backend)
* `scipy>=1.10.0` (Wasserstein-1 distance and statistical analytics)
* `numpy>=1.24.0` & `pandas>=2.0.0` (Kinematic calculations and telemetry data)
* `matplotlib>=3.7.0` (Engineering dashboard plots)
* `opencv-python>=4.8.0` (Simulation video recording)

---

## 4. Quick Start: Unified CLI (`main.py`)

All project tasks can be executed via the unified `main.py` entrypoint from the project root:

| Command | Action |
| :--- | :--- |
| `python main.py` or `python main.py --gui` | Launch interactive Tkinter 4-model engineering dashboard |
| `python main.py --eval` | Run official 11 operational scenario benchmarks (supports `--delay`, `--noise`) |
| `python main.py --intuitiveness` | Run Driver Intuitiveness & IDM reference suite (supports `--delay`, `--noise`) |
| `python main.py --test` | Run the automated verification test suite (48 unittest cases) |
| `python main.py --train` | Train decentralized TD3 direct acceleration policy |
| `python main.py --headless` | Run headless multi-model comparison simulation |
| `python main.py --energy` | Run quantitative kWh energy consumption analysis |
| `python main.py --analytics` | Run policy rollout analytics and generate diagnostic plots |
| `python main.py --rewards` | Generate 24-component reward function audit log and CSV |

### Optional CLI Arguments:
* `--model <path>`: Evaluate or test a specific policy checkpoint (default: `td3_accel_agent.zip`).
* `--delay <seconds>`: Configure perception latency (e.g. `--delay 0.2` for 200 ms radar latency).
* `--noise <meters>`: Configure Gaussian sensor measurement noise std dev (e.g. `--noise 0.25`).

---

## 5. Key Architectural & Scientific Features

### 5.1 Modular Supervisory Architecture & Observation Space

The autonomous agent employs a **Finite-State Supervisory Machine (FSM)** that decouples open-road free cruising from multi-agent car-following:
- **`FREE_CRUISE`**: Activated when $s_{\text{front}} \ge 70.0\text{ m}$ (or no front vehicle is present). The supervisory controller [`VehicleSupervisor`](file:///simulation/supervisor.py) regulates ego velocity to $v_{\text{des}}$ via a jerk-limited kinematic tracking law ($\pm 5.0\text{ m/s}^3$).
- **`CAR_FOLLOWING`**: Activated when a predecessor is acquired within radar range ($s_{\text{front}} \le 65.0\text{ m}$, providing a $5.0\text{ m}$ hysteresis buffer to eliminate state chattering). Direct longitudinal acceleration is actuated by the decentralized RL policy.

#### Canonical 6D Multi-Agent Observation Space
By assigning free-cruise velocity tracking to the supervisor, the RL policy operates on a canonical **6-dimensional observation vector** specialized exclusively for platoon string stability, bilateral cushion regulation, and disturbance rejection:

$$\mathbf{o}_i = \left[ a_{\text{ego}}, \, e_{s,f}, \, \Delta v_f, \, e_{s,b}, \, \Delta v_b, \, \tilde{e}_{s,f} \right]^T$$

| # | Feature Name | Notation | Normalization ($\mu, \sigma$) | Clipping Bounds | Physical Meaning / Formulation |
| :-: | :--- | :---: | :---: | :---: | :--- |
| **0** | `ego_accel` | $a_{\text{ego}}$ | $\mu = 0.0, \sigma = 2.0\text{ m/s}^2$ | Unbounded | Current longitudinal vehicle acceleration $a_{\text{ego}}$ (IMU feedback) |
| **1** | `front_gap_err` | $e_{s,f}$ | $\mu = 0.0, \sigma = 10.0\text{ m}$ | $[-15.0, +15.0]\text{ m}$ | Deviation from dynamic desired headway: $s_{\text{front}} - s_{\text{des,eff}}$ |
| **2** | `front_rel_vel` | $\Delta v_f$ | $\mu = 0.0, \sigma = 4.0\text{ m/s}$ | Unbounded | Front closing rate / relative velocity: $v_{\text{lead}} - v_{\text{ego}}$ |
| **3** | `back_gap_err` | $e_{s,b}$ | $\mu = 0.0, \sigma = 10.0\text{ m}$ | $[-15.0, +15.0]\text{ m}$ | Bilateral rear headway error: $s_{\text{rear}} - s_{\text{rear,des}}$ |
| **4** | `back_rel_vel` | $\Delta v_b$ | $\mu = 0.0, \sigma = 4.0\text{ m/s}$ | Unbounded | Rear relative velocity: $v_{\text{rear}} - v_{\text{ego}}$ |
| **5** | `rel_gap_ratio_err` | $\tilde{e}_{s,f}$ | $\mu = 0.0, \sigma = 0.5$ | $[-1.0, +1.0]$ | Dimensionless headway error ratio: $\frac{s_{\text{front}} - s_{\text{des,eff}}}{\max(s_{\text{des,eff}}, 1.0)}$ |

*(Note: The environment also maintains seamless backward compatibility with legacy 7-dimensional models containing target speed error $e_v$ via dynamic auto-detection). The Track B champion (`models/TD3_76_T3.zip`, also the default `td3_accel_agent.zip`) uses a **9-D** observation: the 6 features above plus an alpha-beta estimate of the front car's acceleration, the closing-rate derivative, and a gated rear-consensus term (see `docs/track_B_report.md`). The Track A champion (`models/TD3_74_T12.zip`) uses the 6-D vector.*

#### Key Observation Coordinate Properties:
1. **Error-State Dynamic Coordinates**: At steady-state equilibrium cruising ($v = v_{\text{des}}, s_{\text{front}} = s_{\text{des}}, a = 0$), **all 7 features are identically 0.0**. This establishes an analytical zero-equilibrium attractor at the origin, eliminating drift.
2. **Dynamic Kinematic Stopping Cushion**: When closing rapidly on a vehicle ($\Delta v_f < -0.5\text{ m/s}$), the effective desired headway dynamically expands assuming comfortable braking deceleration ($a_{\text{comf}} = 3.5\text{ m/s}^2$):
   $$d_{\text{kinematic}} = \frac{(\Delta v_f)^2}{2 \times 3.5}, \quad s_{\text{des,eff}} = s_0 + v_{\text{ego}} \cdot T + d_{\text{kinematic}}$$
3. **Adaptive Target Velocity Blending**: Smoothly transitions between lead vehicle velocity and open-road cruise speed $v_{\text{des}}$ within radar range ($70\text{ m}$), preventing discontinuous jumps in $e_v$.
4. **Sensor Perception Integration**: When `sensor_delay > 0` or `sensor_noise > 0`, the observation tensor directly receives perceived delayed and noisy radar signals, training the policy to be immune to sensor lag.

---

### 5.2 Reinforcement Learning Action Space & Actuation Constraints

* **Action Space**: Single continuous scalar $u_i \in [-1.0, +1.0]$ per follower car, representing commanded longitudinal acceleration:
  $$a_{\text{target}} = u_i \times 5.0\text{ m/s}^2 \in [\text{min\_a}, \text{max\_a}] = [-5.0, +3.0]\text{ m/s}^2$$
* **Physical Jerk Rate Limiter**: Every commanded acceleration is physically constrained by a strict automotive jerk envelope ($\pm 5.0\text{ m/s}^3$):
  $$\Delta a = \text{clip}\left(\frac{a_{\text{target}} - a_{\text{prev}}}{\Delta t}, \, -5.0, \, +5.0\right) \cdot \Delta t, \quad a_t = a_{\text{prev}} + \Delta a$$
* **Automotive Auto-Hold Invariant**: When a vehicle reaches standstill ($v \le 10^{-4}\text{ m/s}$) with $a \le 0$, the physical brake hold takes over:
  $$a = 0.00\text{ m/s}^2, \quad \text{displacement} = 0.00\text{ m}$$
  This prevents unphysical backward rollback drift during stop-and-go jams.

#### 5.2.1 Supervisory Safety Layer Around the RL Policy

The policy output is not sent to the vehicle unmodified. In every evaluation and in the GUI, `RLCity.driver_decision()` (`simulation/rl_city.py`) applies the following rule-based layer to each RL-controlled car, each step:

1. **Mode selection (FSM).** In `FREE_CRUISE` (no car within ~70 m) the policy is ignored and `VehicleSupervisor` tracks $v_{\text{des}}$. The policy acts only in `CAR_FOLLOWING`.
2. **Command conditioning.** The command is clipped to $[\text{min\_a}, \text{max\_a}]$, passed through a soft deadzone of $\pm 0.03\text{ m/s}^2$, then low-pass filtered ($a \leftarrow \alpha\,u + (1-\alpha)\,a_{\text{prev}}$, $\alpha = 0.28$ in calm driving rising to $1.0$, i.e. no filtering, when TTC is short, the policy brakes hard, or the lead car brakes hard nearby).
3. **Emergency braking (AEB) floor.** When perception is degraded (`sensor_delay > 0` or `sensor_noise > 0`) and the model is 6-D, a predictive TTC / stopping-distance check can override the command with a harder braking value. Under nominal perception, and for 9-D models, this floor is inactive. An emergency flag (TTC < 3.4 s, small delay-bounded gap, or hard lead braking within range) is still computed in all cases and raises the jerk limit for braking.
4. **Jerk limiting.** 3 m/s³ normally, 25 m/s³ when braking in an emergency or under AEB (the classical controllers use a fixed 5 m/s³).
5. **Low-speed taper and standstill hold.** Below 0.6 m/s, deceleration is capped at $\max(0.12, 1.5v)$ (except in emergencies). When the car is stopped (or both it and its leader are below 0.02 m/s) acceleration and speed are forced to zero.
6. **Perception conditioning (6-D models, noisy perception only).** An alpha-beta filter smooths the perceived gap and speeds before the supervisor uses them.

The **ACC, BCC and ACC+BCC baselines (`simulation/city.py`) currently get none of these steps**, only clipping and the 5 m/s³ jerk limit. Results in Section 7 therefore compare "TD3 policy + supervisory layer" against bare classical control laws. A like-for-like comparison would put the same layer around the baselines, or report the policy without it.

---

### 5.3 Physically-Convex 24-Component Reward Function

The reward function in `env/accel_traffic_env.py` balances safety, comfort, string stability, headway tracking, and energy efficiency. It is composed of **24 distinct mathematical terms** structured into 8 functional categories:

$$R_i = \sum_{k=1}^{24} r_k$$

#### 🔴 Group 1: Collision Avoidance & Safety Boundary
1. **$r_{\text{collision}}$ (Collision Penalty, $W = -40.0 / -80.0$)**:
   Active when bumper overlap or contact is detected ($s_{\text{front}} < 0.5\text{ m}$). Applies $-40.0$ per collision step, with an additional $-40.0$ penalty on initiation ($-80.0$ total).
2. **$r_{\text{danger}}$ (Progressive Danger Barrier, $W = -15.0 / -4.0$)**:
   Quadratic barrier potential active when $s_{\text{front}} < 4.5\text{ m}$ or $s_{\text{front}} < 0.65 \cdot s_{\text{des}}$:
   $$r_{\text{danger}} = -15.0 \left(\frac{4.5 - s_{\text{front}}}{4.5}\right)^2 - 5.0$$
3. **$r_{\text{safety\_brake}}$ (Decisive Emergency Braking Reward, $W_{\text{pos}} = +3.5, W_{\text{neg}} = -6.0$)**:
   Active when closing rapidly ($\Delta v_f < -1.0\text{ m/s}$). Evaluates required kinematic deceleration $a_{\text{req}} = -(\Delta v_f)^2 / (2(s_{\text{front}} - s_0))$. Rewards matching $a_{\text{req}}$ with $+3.5$; heavily penalizes hesitation with $-6.0$.

#### 🟢 Group 2: Headway Tracking & Gap Regulation
4. **$r_{\text{headway}}$ (Gaussian Sweet-Spot Reward, $W = +2.50$)**:
   Maximizes at exact desired spacing: $r_{\text{headway}} = 2.5 \exp(- (e_{s,f} / 0.25)^2)$ (scaled by $\times 1.25$ for the tail vehicle).
5. **$r_{\text{lag}}$ (Anti-Lag Penalty, $W = -1.50$)**:
   Active when falling significantly behind ($e_{s,f} > 0.35$). Applies linear restoring pull: $r_{\text{lag}} = -1.5 \min(e_{s,f} - 0.35, 3.0)$.
6. **$r_{\text{catchup}}$ (Open-Gap Catch-Up Acceleration, $W_{\text{pos}} = +2.0, W_{\text{neg}} = -4.0$)**:
   Active when gap is wide ($e_{s,f} > 0.35$). Rewards positive throttle ($+2.0$) to re-join the platoon; penalizes braking into an open gap ($-4.0$).
7. **$r_{\text{open\_road\_hesitation}}$ (Open-Road Hesitation Penalty, $W = -4.00$)**:
   Strictly penalizes unprovoked braking ($a < 0$) when cruising below target speed on an open highway.

#### 🔵 Group 3: Velocity Tracking & Smooth Progression
8. **$r_{\text{v\_match}}$ (Relative Velocity Matching, $W = +1.50$)**:
   Gaussian reward maximizing when relative speed is zero: $r_{\text{v\_match}} = 1.5 \exp(- (\Delta v_f / 2.0)^2)$.
9. **$r_{\text{closing\_damp}}$ (Asymmetric Closing Damping, $W = -2.50$)**:
   Penalizes failing to decelerate when overtaking vehicle ahead ($\Delta v_f < -1.0\text{ m/s}, a_{\text{ego}} > a_{\text{lead}}$).
10. **$r_{\text{speed}}$ (Target Speed Matching, $W = +2.00$)**:
    Gaussian reward centered on target speed error: $r_{\text{speed}} = 2.0 \exp(- (e_v / 0.15)^2)$.
11. **$r_{\text{speed\_linear}}$ (Open-Road Linear Speed Pull, $W = -1.50$)**:
    Linear penalty $r_{\text{speed\_linear}} = -1.5 |e_v|$ ensuring open-road cruising at full $v_{\text{des}}$.
12. **$r_{\text{stall}}$ (Anti-Stall Crawling Penalty, $W = -4.00$)**:
    Penalizes crawling at $< 3.0\text{ m/s}$ when the road ahead is wide open.

#### 🟣 Group 4: String Stability & Wave Damping
13. **$r_{\text{string}}$ (Downstream Wave Attenuation, $W_{\text{brake}} = -6.0, W_{\text{acc}} = -3.0$)**:
    Enforces the classical string stability condition $|a_{\text{follower}}| \le |a_{\text{leader}}|$. Penalizes over-braking relative to lead car with $-6.0$, dissipating stop-and-go waves.
14. **$r_{\text{panic\_brake}}$ (Anti-Panic Braking Penalty, $W = -3.50$)**:
    Penalizes harsh unprovoked braking ($a < -1.8\text{ m/s}^2$) when headway is safe.

#### 🟡 Group 5: Standstill Auto-Hold, Queue Packing & Drive-Off Launch
15. **$r_{\text{standstill\_gap}}$ (Queue Headway Spacing, $W_{\text{pos}} = +2.5, W_{\text{neg}} = -4.0$)**:
    Rewards ideal $5.5\text{--}7.2\text{ m}$ queue packing behind stopped traffic ($+2.5$). Penalizes lagging or compressing.
16. **$r_{\text{premature\_stop}}$ (Premature Stop Penalty, $W = -2.50$)**:
    Penalizes stopping $> 2.0\text{ m}$ short of a stopped queue.
17. **$r_{\text{standstill\_hold}}$ (Stationary Auto-Hold Reward, $W_{\text{pos}} = +2.5, W_{\text{creep}} = -4.0$)**:
    Rewards holding $a = 0.00\text{ m/s}^2$ when both lead and ego vehicles are at rest ($+2.5$). Penalizes forward creeping ($-4.0$).
18. **$r_{\text{launch}}$ (Drive-Off Launch Reward, $W_{\text{pos}} = +4.0, W_{\text{hes}} = -3.0$)**:
    When traffic ahead departs, rewards decisive positive launch throttle ($+1.0$ to $+2.2\text{ m/s}^2$) with $+4.0$; penalizes hesitation ($-3.0$).

#### 🟠 Group 6: Bilateral Control & Rear Awareness (BCC)
19. **$r_{\text{bcc\_tailgate}}$ (Rear Tailgating Protection, $W = -2.00$)**:
    Penalizes rear vehicle encroachment when trailing headway compresses below safe buffer.
20. **$r_{\text{bcc\_damp}}$ (Bilateral Velocity Damping, $W = -1.00$)**:
    Synchronizes ego velocity with trailing vehicle velocity during cruising.
21. **$r_{\text{bcc\_consensus}}$ (Bilateral Midpoint Velocity Consensus, $W = +1.50$)**:
    Rewards consensus with the lattice midpoint speed $v_{\text{target}} = 0.5(v_{\text{lead}} + v_{\text{rear}})$.

#### ⚪ Group 7: Passenger Comfort, Jerk & Equilibrium
22. **$r_{\text{accel}}$ (Equilibrium Cruising Bias, $W_{\text{pos}} = +1.0, W_{\text{neg}} = -0.2$)**:
    Biases acceleration toward zero during steady cruising without penalizing active maneuvers.
23. **$r_{\text{jerk}}$ (Passenger Jerk Minimization, $W = -0.60$)**:
    Penalizes step-to-step jerk $(a_t - a_{t-1})^2$. Attenuated by $85\%$ during emergency stops to prioritize safety over comfort.
24. **$r_{\text{act\_delta}}$ (Policy Action-Rate Regularization, $W = -1.50$)**:
    Penalizes high-frequency neural network action fluctuations $|u_t - u_{t-1}|^2$.
25. **$r_{\text{cruise\_lock}}$ (Zero-Drift Cruising Attractor Lock, $W = +3.50$)**:
    Provides a strong $+3.5$ lock onto exactly $a = 0.000000\text{ m/s}^2$ when headway, relative speed, and velocity error are all within equilibrium deadband.

#### 🔋 Group 8: Energy Efficiency
26. **$r_{\text{energy}}$ (Traction Power Proxy, $W = -0.20$)**:
    Penalizes positive mechanical traction power $\max(0, a \cdot v)$, encouraging smooth momentum conservation and regenerative coasting.

---

### 5.4 Master Summary Table: The 8 Modular Reward Groups (Synthesizing All 24 Sub-Components)

The reward function structures all individual control criteria into **8 canonical operational objectives**:
$$R = R_{\text{safety}} + R_{\text{headway}} + R_{\text{velocity}} + R_{\text{string}} + R_{\text{standstill}} + R_{\text{bilateral}} + R_{\text{comfort}} + R_{\text{energy}}$$

| Category | Component | Primary Input Variables | Exact Weight Scale | Output Range | Typical Cruising | Typical Braking | Typical Standstill | Typical Launch |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Safety** | `r_collision` | `has_collided` | **W = -40.0 / -80.0** | `[-80.0, 0.0]` | `0.00` | `0.00` | `0.00` | `0.00` |
| | `r_danger` | `front_gap`, `desired_gap` | **W = -15.0 / -4.0** | `[-20.0, 0.0]` | `0.00` | `0.00` | `0.00` | `0.00` |
| | `r_safety_brake` | `front_gap`, `v_rel_f`, `a` | **W_pos = +3.5, W_neg = -6.0** | `[-6.0, +3.5]` | `0.00` | **`+3.37`** | `0.00` | `0.00` |
| **Headway** | `r_headway` | `front_gap`, `desired_gap` | **W = +2.50 (×1.25 tail)** | `[0.0, +3.125]` | **`+2.50`** | `+2.40` | **`+2.50`** | `+2.10` |
| | `r_lag` | `e_f` | **W = -1.50** | `[-4.5, 0.0]` | `0.00` | `0.00` | `0.00` | `0.00` |
| | `r_catchup` | `e_f`, `a` | **W_pos = +2.0, W_neg = -4.0** | `[-4.0, +2.25]` | `0.00` | `0.00` | `0.00` | `0.00` |
| | `r_open_road_hesitation`| `front_gap`, `v_rel_f`, `v`, `a`| **W = -4.00** | `[-4.0, 0.0]` | `0.00` | `0.00` | `0.00` | `0.00` |
| **Velocity** | `r_v_match` | `v_rel_f` | **W = +1.50** | `[0.0, +1.50]` | **`+1.50`** | `+0.58` | **`+1.50`** | `+0.41` |
| | `r_closing_damp` | `v_rel_f`, `front_gap`, `a`, `a_lead`| **W = -2.50** | `[-10.0, 0.0]` | `0.00` | `-0.25` | `0.00` | `0.00` |
| | `r_speed` | `v`, `target_v` | **W = +2.00** | `[0.0, +2.00]` | **`+2.00`** | `+0.70` | **`+1.97`** | `0.00` |
| | `r_speed_linear` | `v`, `target_v`, `front_gap` | **W = -1.50** | `[-3.0, 0.0]` | `0.00` | `0.00` | `0.00` | `-1.12` |
| | `r_stall` | `v`, `target_v`, `front_gap` | **W = -4.00** | `[-4.0, 0.0]` | `0.00` | `0.00` | `0.00` | `0.00` |
| **String** | `r_string` | `a`, `a_lead`, `e_f` | **W_brk = -6.0, W_acc = -3.0** | `[-24.0, 0.0]` | `0.00` | `0.00` | `0.00` | `0.00` |
| | `r_panic_brake` | `front_gap`, `a` | **W = -3.50** | `[-14.0, 0.0]` | `0.00` | `0.00` | `0.00` | `0.00` |
| **Standstill**| `r_standstill_gap` | `front_gap`, `min_dis`, `v_lead`, `v` | **W_pos = +2.5, W_neg = -4.0** | `[-4.0, +2.5]` | `0.00` | `0.00` | **`+2.50`** | `0.00` |
| | `r_premature_stop` | `front_gap`, `min_dis`, `v` | **W = -2.50** | `[-5.0, 0.0]` | `0.00` | `0.00` | `0.00` | `0.00` |
| | `r_standstill_hold` | `v_lead`, `v`, `front_gap`, `a` | **W_pos = +2.5, W_crp = -4.0** | `[-4.0, +2.5]` | `0.00` | `0.00` | **`+2.41`** | `0.00` |
| | `r_launch` | `v_lead`, `v`, `front_gap`, `a` | **W_pos = +4.0, W_hes = -3.0** | `[-5.0, +4.0]` | `0.00` | `0.00` | `0.00` | **`+3.98`** |
| **BCC** | `r_bcc_tailgate` | `back_gap_raw`, `desired_back_gap`| **W = -2.00** | `[-5.0, 0.0]` | `0.00` | `0.00` | `0.00` | `0.00` |
| | `r_bcc_damp` | `v`, `v_rear` | **W = -1.00** | `[-2.0, 0.0]` | `0.00` | `-0.02` | `0.00` | `0.00` |
| | `r_bcc_consensus` | `v_lead`, `v_rear`, `v` | **W = +1.50** | `[0.0, +1.50]` | **`+1.50`** | `+1.10` | `0.00` | `0.00` |
| **Comfort** | `r_accel` | `a` | **W_pos = +1.0, W_neg = -0.2** | `[-0.2, +1.0]` | **`+1.00`** | `0.00` | **`+0.98`** | `0.00` |
| | `r_jerk` | $\Delta a = a_t - a_{t-1}$ | **W = -0.60 (×0.15 emerg)** | `[-15.0, 0.0]` | `-0.00` | `-0.02` | `-0.00` | `-0.05` |
| | `r_act_delta` | $\Delta u = \|u_t - u_{t-1}\|$ | **W = -1.50 (×0.15 emerg)** | `[-37.5, 0.0]` | `-0.00` | `-0.16` | `-0.00` | `-0.32` |
| | `r_cruise_lock` | `e_f`, `v_rel_f`, `v_err`, `a` | **W = +3.50** | `[0.0, +3.50]` | **`+3.50`** | `0.00` | **`+3.16`** | `0.00` |
| **Energy** | `r_energy` | `a`, `v` | **W = -0.20** | `[-0.2, 0.0]` | `-0.00` | `-0.00` | `-0.00` | `-0.01` |
| **TOTAL STEP** | `TOTAL_R` | Sum of all 24 components | **Direct Algebraic Sum** | `[-100.0, +25.0]` | **`+12.000`** | **`+7.694`** | **`+15.025`** | **`+4.998`** |

---

### 5.5 BCC Cut-In Vulnerability Quantification & Kinematic Safety Envelope ($X$-Factor)
In Bilateral Cruise Control (BCC), a vehicle couples symmetrically to both its predecessor and follower:
```text
a_bcc = -kd * (s_des - s_front) - kv * (v - v_front) + kd * (s_des - s_rear) + kv * (v_rear - v)
```
**The Physical Dilemma:** When a trailing vehicle drops back or halts, the rear deficit `kd * (s_des - s_rear)` becomes strongly negative. This forces the vehicle to decelerate unnecessarily even when the road ahead is wide open. As the lead car pulls away, the forward gap `s_front` balloons outward, inviting adjacent vehicles to cut in. Every cut-in triggers abrupt secondary braking, destabilizing traffic throughput.

**The Kinematic Insertion Envelope ($X$-Factor):**
In `simulation/city.py`, the vehicle's dynamic interaction boundary $X$ is defined as:
```text
G_front_min = v_ego * Tr + (v_lead - v_ego)² / (2 * a_ego) + Lb
G_rear_min  = v_rear * Tr + (v_rear - v_ego)² / (2 * a_rear) + Lb
X = G_front_min + Le + G_rear_min
```
where $T_r = 0.8\text{ s}$, $L_e = 5.0\text{ m}$, $L_b = 2.0\text{ m}$, $a_{\text{ego}} = 5.0\text{ m/s}^2$, and $a_{\text{rear}} = 3.5\text{ m/s}^2$.
* An adjacent vehicle physically requires: the leader safe buffer ($G_{\text{front,min}}$), its own vehicle footprint ($L_e$), and the follower safe buffer ($G_{\text{rear,min}}$).
* **$X$ is the exact physical clearance envelope required for an unforced vehicle cut-in.**
* When $s_{\text{front}} < X$: Cut-in is physically constrained or blocked.
* When $s_{\text{front}} \ge X$: Gap exceeds the full 3-car safety envelope (cut-in invited).
* When $s_{\text{front}} \gg X$: Catastrophic gap dilation.

**Formulated Metrics (`evaluation/cut_in_metrics.py`):**
1. **Dimensionless $X$-Ratio ($\Xi$)**: $\Xi(t) = s_{\text{front}}(t) / X(t)$, with critical cut-in threshold $\Xi = 1.0\times$.
2. **$X$-Breach Duration ($T_X$)**: Accumulated duration (s) and trip fraction (%) where $s_{\text{front}} > X$.
3. **Cut-In Vulnerability Index ($\text{CIVI}_X$)**: Time-averaged excess ratio $\frac{1}{T} \int \max(0, \Xi(t) - 1) \, dt$.
4. **Time Headway Exposure**: Duration (s) with time headway $h = s_{\text{front}} / \max(v, 0.5) > 2.0\text{ s}$.
5. **Poisson Cut-In Arrival Probability ($P(\text{Cut-In})$)**: Poisson hazard model based on empirical highway gap acceptance:
   $$\lambda(t) = \lambda_0 \cdot \left(\frac{\max(0, s_{\text{front}}(t) - X(t))}{X(t)}\right)^\gamma, \quad P(\text{Cut-In}) = 1 - \exp\left(-\int_0^T \lambda(t) \, dt\right)$$
6. **Disturbance Leakage Ratio**: $\eta_{\text{leak}} = \Delta s_{\text{front}} / \Delta s_{\text{rear}}$.

---

### 5.6 Driver Intuitiveness Index (DII) & Human Reference Benchmarking

#### Why DII Exists: Beyond Collision Avoidance
In automated vehicle control, preventing collisions (zero accidents) and tracking a target speed are necessary, but **insufficient** conditions for human passenger acceptance:
* A controller can achieve zero collisions while driving like an alarming robot—slamming the brakes unexpectedly on open highways (phantom braking), rapidly hunting between throttle and brakes multiple times per second, or creeping uncomfortably close to large trucks.
* Pure Bilateral Cruise Control (BCC) frequently causes severe passenger distress by braking hard when a trailing car slows down, even when the road ahead is completely empty.

To address this, the **Driver Intuitiveness Index (DII)** was developed as a standardized, composite in-cabin human experience metric ($0\text{--}100$) evaluating whether an autonomous controller drives like an experienced, calm human chauffeur.

#### Mathematical Formulation
The composite DII score is computed as:
$$\text{DII} = 100 \times \left(0.30 \cdot C_1 + 0.25 \cdot C_2 + 0.15 \cdot C_3 + 0.20 \cdot C_4 + 0.10 \cdot C_5\right) \times R_{\text{decoup}}$$

Each component represents a distinct dimension of the in-cabin human driving experience:

1. **$C_1$: Appropriateness & Phantom-Braking Resistance ($w = 0.30$)**
   * *What it evaluates:* Measures whether every braking action is contextually justified by actual traffic hazards ahead.
   * *Phantom Braking Detection:* Penalizes deceleration ($a < -1.0\text{ m/s}^2$) when the forward road is wide open ($s_{\text{front}} > 1.2 \cdot s_{\text{des}}$) and closing speed is non-positive ($v_{\text{rel}} \le 0$).
   * *Rear-Induced Deceleration:* Penalizes braking triggered exclusively by trailing vehicle dropouts when forward headway is completely safe.
   * *Missed Deceleration:* Penalizes failure to brake when rapidly closing on a vehicle ($a_{\text{req}} = \frac{v_{\text{rel}}^2}{2(s - s_0)} > 2.0\text{ m/s}^2$).

2. **$C_2$: Smoothness & Ride Quality ($w = 0.25$)**
   * *What it evaluates:* Passenger physical ride comfort and motion sickness mitigation.
   * *Formulation:* Evaluates root-mean-square jerk:
     $$\text{RMS Jerk} = \sqrt{\frac{1}{T}\int_0^T \left(\frac{da}{dt}\right)^2 dt}$$
   * Penalizes jerk exceeding passenger comfort thresholds ($\text{RMS Jerk} \le 1.5\text{ m/s}^3$).

3. **$C_3$: Calmness & Throttle Hunting Suppression ($w = 0.15$)**
   * *What it evaluates:* Throttle stability and steady-state consistency.
   * *Formulation:* Counts the frequency of acceleration sign flips per minute (ignoring small deadband $|a| \le 0.1\text{ m/s}^2$).
   * *Human Intuitiveness:* Skilled human drivers do not rapidly toggle between acceleration and braking; an intuitive controller holds a calm, steady pedal state.

4. **$C_4$: Comfort Margin & Buffer Headroom ($w = 0.20$)**
   * *What it evaluates:* Preservation of psychological safety cushions.
   * *Formulation:* Enforces $s_{\text{front}} \ge 0.8 \cdot s_{\text{des}}$. Penalizes tailgating or encroaching uncomfortably close to the predecessor.

5. **$C_5$: Traction Efficiency & Smooth Economy ($w = 0.10$)**
   * *What it evaluates:* Energy efficiency, smooth momentum conservation, and regenerative coasting.

6. **$R_{\text{decoup}}$: Rear Decoupling Autonomy (Multiplier $\in [0, 1]$)**
   * *What it evaluates:* Independence from trailing vehicle dropouts. In bilateral control, when a rear vehicle slows down or exits, does the ego vehicle panic-brake or smoothly decouple and maintain forward highway speed?

---

#### What is the Human Reference (IDM), and Why Compare Against It?
The **Intelligent Driver Model (IDM)** (Treiber, Hennecke, & Helbing, 2000) is the global gold standard mathematical model of human car-following behavior in transportation science:
$$\dot{v} = a_{\text{max}} \left[ 1 - \left(\frac{v}{v_0}\right)^\delta - \left(\frac{s^*(v, \Delta v)}{s}\right)^2 \right]$$
$$s^*(v, \Delta v) = s_0 + \max\left(0, v T + \frac{v \Delta v}{2\sqrt{a_{\text{max}} b}}\right)$$

By simulating calibrated IDM human driver models under the exact same scenario disturbances, we obtain an empirical human driving baseline. This allows us to quantify whether the autonomous agent drives like an experienced human driver or exhibits alien, synthetic, or unnatural behaviors.

We benchmark against two distinct IDM reference configurations:
1. **Gap-Matched IDM Reference** ($s_0 = 6.0\text{ m}, T = 0.8\text{ s}, a_{\text{max}} = 1.5\text{ m/s}^2, b = 2.0\text{ m/s}^2$):
   * Calibrated to match the autonomous simulator's equilibrium spacing ($s = s_0 + v \cdot T$).
   * *Why it is used:* Directly isolates controller acceleration style, braking timing, and smoothness from static spacing offsets.
2. **Default Textbook IDM Reference** ($s_0 = 2.0\text{ m}, T = 1.5\text{ s}, a_{\text{max}} = 1.5\text{ m/s}^2, b = 2.0\text{ m/s}^2$):
   * Standard commuter calibration from highway traffic flow literature.
   * *Why it is used:* Benchmarks against everyday commuter behavior on open expressways.

#### Statistical Comparison Metrics
* **Acceleration RMSE ($\text{m/s}^2$)**: Measures step-by-step physical acceleration divergence from human response.
* **Gap RMSE ($\text{m}$)**: Spatial deviation in following distance.
* **Wasserstein-1 Distance ($W_1$) on Acceleration**: Earth Mover's Distance measuring the statistical distribution shift between controller and human acceleration probability densities.
* **Wasserstein-1 Distance ($W_1$) on Time Headway**: Measures distribution shift in time headway $h(t) = s(t) / v(t)$.
* **Human Similarity Score**: Normalized index $S = \exp(-\text{RMSE} / 0.5) \in [0, 1]$, where $1.0$ indicates identical driving fidelity.

---

### 5.7 Configurable Perception Delay & Sensor Noise
* Autonomous vehicles face real-world pipeline latency (radar sampling, sensor fusion, V2X communication) and measurement noise.
* Configurable parameters `sensor_delay` (s) and `sensor_noise` (m) operate uniformly across `City.init(...)`, `RLCity`, `AccelTrafficEnv.get_city_obs()`, IDM vehicles, CLI arguments, and GUI controls.
* Ground truth and perceived states are cleanly decoupled via a dynamic FIFO buffer.

---

### 5.8 Training vs. Testing Methodology & Scenario-Based Domain Randomization (SBDR)

To maintain rigorous scientific standards, eliminate data leakage, and ensure zero-shot generalization, the framework enforces a strict architectural boundary between **Training Mode** and **Testing Mode**:

* **Testing Mode (Evaluation Benchmarks)**: Evaluates all 4 controllers (ACC, BCC, ACC+BCC, RL) and human IDM on **11 fixed, standardized, deterministic operational scenarios**. Every timestamp, insertion gap, and speed inflection is frozen so all controllers are judged on the exact same playing field.
* **Training Mode (`env/accel_traffic_env.py`)**: Uses **Scenario-Based Domain Randomization (SBDR)** across **11 operational archetypes**. The RL policy never sees static timestamps; instead, it is exposed to randomized physical distributions of each maneuver archetype, forcing the neural network to master fundamental car-following physics, cut-in recovery, and dynamic equilibrium.

#### How Cut-In and Cut-Out Scenarios are Simulated

Because the simulation models longitudinal car-following dynamics along a continuous roadway, lane changes (cut-in / cut-out) are modeled through their physical longitudinal footprints, spatial discontinuities, and radar observation jumps:

1. **Simulating Cut-Out (Vehicle Departure / Open-Lane Vacuum):**
   * *Mechanism:* At scheduled step $t_{\text{cut-out}}$ (or via `rear_cutout_time`), a vehicle leaves the lane and is flagged with `car.has_exited = True`.
   * *Sensor & Physics Impact:* The vehicle is instantly removed from active tracking (`cars_same_road`). The follower vehicle's radar experiences an instantaneous **upward step-discontinuity in forward gap** ($\Delta s_{\text{front}} \to +35\text{ to }+55\text{ m}$), suddenly revealing open highway ahead.
   * *Control Challenge:* Tests whether the controller can smoothly accelerate and settle into cruising equilibrium without aggressive overshooting or passenger-discomfort jerk.

2. **Simulating Cut-In (Adjacent Vehicle Insertion):**
   The framework treats cut-ins through two distinct, complementary approaches:
   * **A. Evaluative Cut-In Vulnerability (Kinematic $X$-Envelope):**
     In classical BCC, when a rear vehicle slows down, the ego vehicle brakes and causes the forward gap to balloon ($50\text{--}170\text{ m}$). We evaluate whether the gap exceeds the kinematic insertion envelope $X(v, v_L, v_F) = G_{\text{front,min}} + L_e + G_{\text{rear,min}}$, and calculate exposure time $T(s_f > X)$, the vulnerability index $\text{CIVI}_X$, and the stochastic Poisson cut-in probability $P(\text{Cut-In})$.
   * **B. Dynamic Physical Step-Cut-In (Active Disturbance Injection):**
     In `env/accel_traffic_env.py`, at a randomized step $t_{\text{cut}} \in [15, 45\text{ s}]$, a vehicle cuts in directly ahead of the follower vehicle. The predecessor position shifts closer to create an immediate tight insertion gap $s_{\text{cut}} \in [4.0, 8.5\text{ m}]$ with a relative merge speed $\Delta v \in [-2.5, +1.5\text{ m/s}]$. The ego vehicle's radar registers a severe gap compression ($s_{\text{front}} \ll s_{\text{des}}$) and closing speed, forcing the RL policy to execute controlled, collision-free braking and smoothly re-expand the headway cushion without triggering a rear-end cascade.

#### The 11 Training Scenario Archetypes in `env/accel_traffic_env.py`

| # | Archetype ID | Episode Distribution | Randomization Parameters | Training Objective |
| :-: | :--- | :---: | :--- | :--- |
| **1** | `steady_cruise` | ~9.1% | $v_{\text{des}} \in [12, 28\text{ m/s}]$, $s_0 \in [5, 7\text{ m}]$ | Zero-oscillation headway lock & cruise energy efficiency |
| **2** | `urban_stop_and_go` | ~9.1% | Random empirical CSV trace (`data.csv`, `data1.csv`, `data2.csv`) | Real-world stop-and-go transient shockwave damping |
| **3** | `full_stop_queue` | ~9.1% | Decel duration 3–4.5s, standstill hold 10–20s, launch 4–6s | Auto-hold zero-speed boundary & smooth queue restarts |
| **4** | `lead_emergency_braking` | ~9.1% | Emergency brake $-4.5\text{ to }-5.0\text{ m/s}^2$ from highway speed | Collision avoidance barrier functions & critical braking |
| **5** | `sinusoidal_wave` | ~9.1% | Amplitude $A \in [2.5, 4.5\text{ m/s}]$, period $T \in [12, 22\text{ s}]$ | String stability: upstream harmonic shockwave attenuation |
| **6** | `lead_cut_in` | ~9.1% | $t_{\text{cut}} \in [15, 45\text{ s}]$, $s_{\text{cut}} \in [4.0, 8.5\text{ m}]$, $\Delta v \in [-2.5, 1.5\text{ m/s}]$ | Gap-compression recovery without panic-braking pileups |
| **7** | `lead_cut_out` | ~9.1% | $t_{\text{out}} \in [15, 45\text{ s}]$, gap expansion $\Delta s \in [35, 55\text{ m}]$ | Smooth gap closure without over-throttling or jerk |
| **8** | `aggressive_tailgater` | ~9.1% | $t_{\text{tail}} \in [10, 30\text{ s}]$, rear speed $v_{\text{des}} + 6\text{ m/s}$ | Bilateral cushion balancing under intense rear squeeze |
| **9** | `speed_drop_recovery` | ~9.1% | Slowdown $22 \to 6\text{ m/s}$, low-speed hold 15–30s, ramp-up | Shockwave dissipation without excessive brake overshoot |
| **10**| `mixed_idm_traffic` | ~9.1% | 1–2 follower cars assigned IDM ($a_{\text{max}}, b, T, s_0$ randomized) | Heterogeneous multi-agent co-existence with human drivers |
| **11**| `highway_empirical_highd`| ~9.1% | Authentic highD speed flutter ($v \in [17.8, 25.5\text{ m/s}]$) | High-speed tracking stability under empirical human wandering |

---

## 6. The 11 Official Curated Operational Benchmark Scenarios

The framework provides 11 curated, non-redundant operational scenarios evaluating stability, comfort, cut-in resistance, and multi-agent coordination:

| # | Scenario ID | Cars | Duration | Primary Disturbance / Profile | Operational Focus |
| :-: | :--- | :-: | :-: | :--- | :--- |
| **1** | `steady_cruise_15` | 15 | 40s | Constant $v_{\text{des}} = 15\text{ m/s}$ | Equilibrium car-following & energy baseline |
| **2** | `urban_stop_and_go` | 15 | 60s | Empirical `data.csv` stop-and-go micro-trip | Real-world stop-and-go transient response |
| **3** | `full_stop_standstill_hold` | 15 | 60s | Brake to 0 m/s, hold 29s standstill, restart | Full platoon queue packing & auto-hold |
| **4** | `lead_emergency_braking` | 15 | 40s | Emergency stop ($-4.5\text{ m/s}^2$ down to 0) | Severe front braking & minimum safety gap |
| **5** | `sinusoidal_string_stability` | 15 | 60s | Harmonic wave ($15 \pm 4\text{ m/s}$, period 15s) | Upstream shockwave damping ratio |
| **6** | `three_car_trailing_halt` | 3 | 30s | At $t=5\text{s}$ Car 2 (rear) halts; Car 0 cruises | **BCC Decoupling Stress**: Car 1 must not phantom-brake or balloon front gap |
| **7** | `three_car_lead_stop` | 3 | 30s | At $t=5\text{s}$ Car 0 stops; Car 2 follows | **Bilateral Buffer Stress**: Car 1 stops safely while buffer with Car 2 is tracked |
| **8** | `aggressive_rear_tailgater` | 15 | 40s | Car 14 surges to $22\text{ m/s}$ behind platoon | **Forward Squeeze Stress**: Resisting being pushed forward into lead cars |
| **9** | `internal_car3_emergency_brake`| 15 | 40s | Internal Car 2 (3rd car) hard brakes to 0 | **Platoon Rupture**: Cars 3–14 stop; Car 1 does not panic-brake |
| **10**| `mixed_heterogeneous_traffic` | 15 | 50s | 50% Auto / 50% IDM (Aggressive, Cautious, Normal) | Mixed traffic stability with diverse non-random human drivers |
| **11**| `highway_empirical_highd` | 15 | 60s | Real-world highD/NGSIM trajectory (`highway_traffic.csv`)| High-speed tracking & comfort under authentic human speed flutter |

### Detailed Breakdown: What Each Scenario is Used For

#### 1. Steady Highway Cruise (`steady_cruise_15`)
* **What it simulates:** Free-flow highway cruising at a steady target speed ($v_{\text{des}} = 15.0\text{ m/s} \approx 54\text{ km/h}$) without upstream disturbances.
* **Why we use it:** Serves as the fundamental equilibrium baseline. Tests whether the controller can hold a constant headway ($s = 18.0\text{ m}$) without steady-state gap drift, hunting, or micro-oscillations.
* **What it tests:** Baseline energy consumption (kWh), zero-drift cruising lock, and basic car-following stability.

#### 2. Urban Stop-and-Go (`urban_stop_and_go`)
* **What it simulates:** Real-world urban driving loaded from empirical chassis dynamometer sensor data (`data.csv`), featuring continuous stop-and-go speed drops, transient accelerations, and frequent creep phases.
* **Why we use it:** Evaluates transient shockwave damping and ride quality in congested urban corridors where vehicles cannot settle into equilibrium.
* **What it tests:** Response to real-world transient micro-trips, avoidance of abrupt acceleration-braking sign flips, and energy regeneration/coasting.

#### 3. Platoon Full Stop & Standstill Hold (`full_stop_standstill_hold`)
* **What it simulates:** Approaching a red traffic light or expressway bottleneck: the 15-car platoon decelerates from 15 m/s to 0 m/s, holds a full standstill for 29 seconds, and decisively restarts back to cruising speed.
* **Why we use it:** Tests the transition from dynamic car-following to stationary queue packing, zero-velocity brake hold, and drive-off launching.
* **What it tests:** Eliminating unphysical backward drift at $v = 0$ (automotive auto-hold invariant), ensuring uniform queue spacing ($6.0\text{ m}$ buffer), preventing chattering against jerk limiters, and launching without collision when the queue resumes.

#### 4. Lead Vehicle Emergency Braking (`lead_emergency_braking`)
* **What it simulates:** Severe emergency stop: the lead vehicle abruptly executes maximum emergency deceleration ($-4.5\text{ m/s}^2$ down to 0).
* **Why we use it:** Ultimate active safety stress test. Evaluates whether the collision-avoidance barrier functions prevent tail-end pileups down the platoon.
* **What it tests:** Worst-case minimum gap headroom, emergency stopping reaction time, and prevention of downstream collision cascades under severe front deceleration.

#### 5. Sinusoidal Traffic Wave & String Stability (`sinusoidal_string_stability`)
* **What it simulates:** Continuous harmonic velocity wave at the head of the platoon ($v(t) = 15.0 + 4.0 \sin(2\pi t / 15.0)\text{ m/s}$).
* **Why we use it:** Classic frequency-domain string stability test. In string-unstable platoons, upstream speed perturbations amplify downstream, generating phantom traffic jams.
* **What it tests:** Disturbance attenuation ratio $\text{Wave Ratio} = \frac{\max(|a_{\text{follower}}|)}{\max(|a_{\text{leader}}|)}$. A string-stable controller must achieve $\text{Wave Ratio} \le 1.0$.

#### 6. Minimalist 3-Car: Trailing Vehicle Brakes to Halt (`three_car_trailing_halt`)
* **What it simulates:** Exactly 3 cars (Leader Car 0, Ego Car 1, Trailing Car 2). At $t = 5\text{ s}$, Car 2 suddenly slams its brakes to a complete halt, while Car 0 continues cruising forward at 15 m/s.
* **Why we use it:** **The Definitive BCC Decoupling & Cut-In Promotion Test**. In pure BCC, Car 1's rear gap term becomes huge, causing it to phantom-brake and let the front gap balloon to over 170 m (inviting dangerous cut-ins).
* **What it tests:** Whether the controller can dynamically decouple from a trailing vehicle that drops out, maintaining forward headway with Car 0 without phantom braking or opening gap dilation ($\Xi \le 1.0\times$).

#### 7. Minimalist 3-Car: Lead Vehicle Emergency Stop (`three_car_lead_stop`)
* **What it simulates:** Exactly 3 cars. At $t = 5\text{ s}$, Leader Car 0 emergency brakes to a halt, while Trailing Car 2 continues approaching.
* **Why we use it:** **Bilateral Buffer Balancing**. Tests whether Car 1 can decelerate safely behind Car 0 while monitoring Car 2 behind it, choosing an optimal deceleration profile that does not provoke a rear-end collision from Car 2.
* **What it tests:** Dual-boundary collision prevention, balanced bilateral gap spacing, and emergency stopping under trailing pressure.

#### 8. Aggressive Rear Tailgater (`aggressive_rear_tailgater`)
* **What it simulates:** A 15-car platoon is cruising at 15 m/s when the rearmost vehicle (Car 14) accelerates aggressively to 22 m/s, tailgating the platoon.
* **Why we use it:** **Forward Squeeze Stress**. In naive bilateral control, rear pressure pushes preceding vehicles forward into their predecessors.
* **What it tests:** Whether vehicles maintain their own forward safety cushion when pressurized from the rear, resisting being "shoved" forward into lead vehicles.

#### 9. Internal Platoon Rupture: Car #3 Emergency Brakes (`internal_car3_emergency_brake`)
* **What it simulates:** Platoon rupture inside the string: while 15 cars cruise at 15 m/s, Car #2 (the 3rd car) suddenly slams its brakes to a complete halt.
* **Why we use it:** Tests asymmetric dual-segment reaction:
  * Downstream cars (Cars 0 and 1 ahead of Car 2) must ignore the rear rupture and maintain smooth 15 m/s cruising.
  * Upstream cars (Cars 3–14 behind Car 2) must execute emergency stops without pileups.
* **What it tests:** Segmentation capability—preventing downstream vehicles from panic-braking when a rupture occurs behind them.

#### 10. Mixed Heterogeneous Traffic (`mixed_heterogeneous_traffic`)
* **What it simulates:** 50% autonomous controllers interleaved with 50% diverse, non-random human IDM driver profiles:
  * Aggressive Humans (Cars 2, 8, 14): short time headway ($T = 0.8\text{ s}$), rapid acceleration ($a = 2.5\text{ m/s}^2$).
  * Cautious Humans (Cars 4, 10): long headway ($T = 1.8\text{ s}$), gentle acceleration ($a = 1.0\text{ m/s}^2$), wide bumper buffer ($s_0 = 8\text{ m}$).
  * Normal Humans (Cars 6, 12): standard commuter driver profile ($T = 1.2\text{ s}, s_0 = 5\text{ m}$).
* **Why we use it:** Evaluates real-world mixed-autonomy deployment where autonomous vehicles must co-exist with unpredictable human drivers of varying aggression.
* **What it tests:** Platoon stability, absence of resonance, and safety robustness when sandwiched between human vehicles.

#### 11. Real-World Highway Cruise (`highway_empirical_highd`)
* **What it simulates:** Authentic high-speed highway trajectory loaded from empirical drone radar datasets (highD / NGSIM) in `data/highway_traffic.csv` ($v_{\text{des}} = 24.0\text{ m/s} \approx 86.4\text{ km/h}$). Features natural human speed wander (22–25.5 m/s) and a phantom shockwave deceleration trough down to 17.8 m/s between $t = 24\text{--}34\text{ s}$.
* **Why we use it:** Bridges the gap between synthetic benchmark curves and authentic human highway behavior.
* **What it tests:** High-speed tracking precision, passenger ride comfort under human micro-flutter, and shockwave absorption under empirical highway traffic dynamics.

---

## 7. Quantitative Benchmark Results

All numbers in this section were regenerated on 2026-12-15 by `scripts/generate_readme_results.py` from two checkpoints:

* **RL A** = Track A champion `models/TD3_74_T12.zip` (6-D observation).
* **RL B** = Track B champion `models/TD3_76_T3.zip` (9-D observation; the root `td3_accel_agent.zip` is a byte-identical copy).
* ACC, BCC, ACC+BCC and the IDM references do not depend on the RL model (taken from the `TD3_76_T3` run).

RL rows include the supervisory layer of [Section 5.2.1](#521-supervisory-safety-layer-around-the-rl-policy); the classical baselines run without it. The full machine-generated tables, with the exact sources and definitions, are in [`docs/readme_results.md`](docs/readme_results.md); raw numbers are in `docs/readme_results.json`. To regenerate (also accepts several seeds per track and then reports mean ± std):

```bash
.venv\Scripts\python.exe scripts/generate_readme_results.py --track-a models/TD3_74_T12.zip --track-b models/TD3_76_T3.zip
```

Earlier versions of this README reported TD3_49-era numbers (e.g. RL DII 81.5, 52.4 flips/min, plots from TD3_71); those have been removed. Note that the regenerated baselines differ from the old table in one important way: **ACC now has 8 collision steps (min gap −1.67 m) in `urban_stop_and_go`** under nominal perception, where the old table reported 0.

### Overall 11-Scenario Driver Intuitiveness Index (DII)
Source: `evaluation/driver_intuitiveness.py` (`run_driver_intuitiveness_suite`), nominal perception. Means over the 11 scenarios; Min Gap is the minimum over scenarios; Collision steps are summed.

| Controller | DII | C1 Approp | C2 Smooth | C3 Calm | C4 Comfort | R-Decoup | RMS Jerk (m/s³) | Flips/min | Wave Ratio | Min Gap (m) | Collision steps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACC** | 89.2 | 0.95 | 0.81 | 0.81 | 0.89 | 1.00 | 0.84 | 2.5 | 5.22 | -1.67 | 8 |
| **BCC** | 84.8 | 0.83 | 0.88 | 0.79 | 0.87 | 0.87 | 0.43 | 2.2 | 8.11 | 1.00 | 0 |
| **ACC+BCC** | 85.4 | 0.84 | 0.84 | 0.78 | 0.93 | 0.88 | 0.60 | 2.6 | 8.36 | 2.53 | 0 |
| **RL A** (TD3_74_T12) | 93.4 | 1.00 | 0.83 | 0.87 | 0.97 | 1.00 | 0.73 | 2.2 | 5.03 | 4.93 | 0 |
| **RL B** (TD3_76_T3) | 92.9 | 1.00 | 0.83 | 0.84 | 0.97 | 1.00 | 0.63 | 2.8 | 5.02 | 5.03 | 0 |
| **IDM (Gap-Ref)** | 80.9 | 0.92 | 0.89 | 0.37 | 0.95 | 0.91 | 0.47 | 0.5 | 5.57 | 4.49 | 1 |
| **IDM (Default)** | 70.5 | 0.79 | 0.86 | 0.16 | 0.95 | 0.77 | 0.54 | 1.7 | 9.99 | 2.00 | 1 |

### Overall 11-Scenario Cut-In Vulnerability & $X$-Factor
Source: same run as Table 1. Max Gap / Peak Ξ / Peak P(cut-in) are maxima over scenarios; T(s_f>X) and Hw>2 s are summed; CIVI_X and leakage are means.

| Controller | Max Gap (m) | Peak s_f/X (Ξ) | Total T(s_f>X) (s) | Mean CIVI_X | Total Hw>2 s (s) | Peak Cut-In Prob | Leakage Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACC** | 43.4 | 0.88× | 0.0 | 0.000 | 15.0 | 0.0% | 0.44 |
| **BCC** | 265.2 | 7.23× | 82.9 | 0.120 | 113.8 | 99.3% | 0.60 |
| **ACC+BCC** | 57.2 | 1.01× | 2.0 | 0.000 | 110.2 | 0.0% | 0.49 |
| **RL A** (TD3_74_T12) | 34.9 | 0.63× | 0.0 | 0.000 | 19.2 | 0.0% | 0.98 |
| **RL B** (TD3_76_T3) | 28.4 | 0.66× | 0.0 | 0.000 | 23.9 | 0.0% | 0.38 |
| **IDM (Gap-Ref)** | 83.5 | 1.76× | 161.0 | 0.005 | 320.3 | 40.2% | 2.04 |
| **IDM (Default)** | 105.1 | 1.97× | 235.7 | 0.014 | 378.5 | 56.6% | 1.45 |

### Scenario 6 Isolation (`three_car_trailing_halt`, Trailing Car Stops at $t=5\text{ s}$)
| Controller | Max Gap (m) | Mean X (m) | Peak Ξ | T(s_f>X) (s) | CIVI_X | Hw>2 s (s) | Cut-In Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACC** | 18.0 | 53.3 | 0.45× | 0.0 | 0.000 | 0.0 | 0.0% |
| **BCC** | 171.8 | 37.4 | 4.69× | 18.7 | 1.124 | 21.1 | 79.6% |
| **ACC+BCC** | 56.0 | 49.2 | 0.99× | 0.0 | 0.000 | 20.4 | 0.0% |
| **RL A** (TD3_74_T12) | 18.0 | 53.3 | 0.45× | 0.0 | 0.000 | 0.0 | 0.0% |
| **RL B** (TD3_76_T3) | 18.0 | 53.3 | 0.45× | 0.0 | 0.000 | 0.0 | 0.0% |

### Scenario 11 Isolation (`highway_empirical_highd`, highD / NGSIM Empirical Highway Trajectory)
| Controller | DII | RMS Jerk (m/s³) | Flips/min | Min Gap (m) | Max Gap (m) | Peak Ξ | CIVI_X | Cut-In Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACC** | 83.9 | 0.40 | 11.0 | 18.40 | 28.6 | 0.49× | 0.000 | 0.0% |
| **BCC** | 89.1 | 0.21 | 6.6 | 18.87 | 27.6 | 0.49× | 0.000 | 0.0% |
| **ACC+BCC** | 85.7 | 0.30 | 9.6 | 18.03 | 28.9 | 0.49× | 0.000 | 0.0% |
| **RL A** (TD3_74_T12) | 89.9 | 0.72 | 6.2 | 16.08 | 34.9 | 0.63× | 0.000 | 0.0% |
| **RL B** (TD3_76_T3) | 89.8 | 0.28 | 4.1 | 12.63 | 28.4 | 0.49× | 0.000 | 0.0% |
| **IDM (Gap-Ref)** | 81.4 | 0.29 | 1.1 | 24.53 | 83.5 | 1.53× | 0.008 | 18.4% |

### Similarity to the IDM Human Reference
Source: same run as Table 1. Human similarity = exp(-accel RMSE / 0.5).

| Controller | Accel RMSE vs Gap-Ref IDM | W1 headway vs Gap-Ref (s) | Similarity (Gap-Ref) | Accel RMSE vs Default IDM | W1 headway vs Default (s) | Similarity (Default) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACC** | 0.878 | 0.601 | 0.301 | 0.948 | 0.884 | 0.244 |
| **BCC** | 0.668 | 1.358 | 0.302 | 0.755 | 1.524 | 0.257 |
| **ACC+BCC** | 0.785 | 0.549 | 0.287 | 0.857 | 0.742 | 0.243 |
| **RL A** (TD3_74_T12) | 0.639 | 0.585 | 0.359 | 0.723 | 0.873 | 0.291 |
| **RL B** (TD3_76_T3) | 0.606 | 0.590 | 0.381 | 0.693 | 0.876 | 0.309 |

### Per-Scenario Energy, Shockwave Ratio and Collisions
Source: `evaluation/evaluate_all_scenarios.py` (`evaluate_model_on_scenarios`). Energy = total traction energy of all cars (kWh); Wave = max follower deceleration / disturbance deceleration; Coll = collision steps (front contact, gap < 0.5 m).

| # | Scenario | Energy ACC | Energy BCC | Energy ACC+BCC | Energy RL A | Energy RL B | Wave ACC | Wave BCC | Wave ACC+BCC | Wave RL A | Wave RL B | Coll ACC/BCC/ACC+BCC | Coll RL A | Coll RL B | Min Gap RL A (m) | Min Gap RL B (m) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `steady_cruise_15` | 0.881 | 0.881 | 0.881 | 0.881 | 0.881 | 0.00× | 0.00× | 0.00× | 0.00× | 0.00× | 0/0/0 | 0 | 0 | 18.00 | 18.00 |
| 2 | `urban_stop_and_go` | 3.315 | 1.716 | 1.886 | 1.817 | 1.762 | 1.00× | 0.92× | 0.93× | 0.96× | 0.95× | 8/0/0 | 0 | 0 | 5.99 | 5.77 |
| 3 | `full_stop_standstill_hold` | 1.176 | 0.934 | 1.029 | 1.075 | 0.994 | 0.92× | 0.80× | 0.84× | 0.90× | 0.87× | 0/0/0 | 0 | 0 | 4.94 | 5.04 |
| 4 | `lead_emergency_braking` | 0.524 | 0.525 | 0.524 | 0.530 | 0.486 | 1.00× | 1.00× | 1.00× | 0.99× | 0.99× | 0/0/0 | 0 | 0 | 4.94 | 5.03 |
| 5 | `sinusoidal_string_stability` | 5.556 | 3.326 | 5.061 | 2.704 | 2.307 | 2.30× | 0.97× | 1.96× | 1.17× | 0.97× | 0/0/0 | 0 | 0 | 11.58 | 10.22 |
| 6 | `three_car_trailing_halt` | 0.096 | 0.068 | 0.118 | 0.096 | 0.096 | 0.00× | 0.44× | 0.31× | 0.00× | 0.00× | 0/0/0 | 0 | 0 | 18.00 | 18.00 |
| 7 | `three_car_lead_stop` | 0.024 | 0.024 | 0.024 | 0.025 | 0.024 | 1.00× | 0.98× | 1.00× | 0.98× | 0.98× | 0/0/0 | 0 | 0 | 5.75 | 5.61 |
| 8 | `aggressive_rear_tailgater` | 1.045 | 1.546 | 1.072 | 1.045 | 1.050 | 0.00× | 1.02× | 1.31× | 0.00× | 0.02× | 0/0/0 | 0 | 0 | 18.00 | 16.19 |
| 9 | `internal_car3_emergency_brake` | 0.290 | 0.268 | 0.325 | 0.294 | 0.273 | 1.11× | 1.08× | 1.11× | 1.09× | 1.09× | 0/0/0 | 0 | 0 | 4.93 | 5.04 |
| 10 | `mixed_heterogeneous_traffic` | 1.117 | 1.044 | 1.119 | 1.071 | 1.084 | 0.70× | 1.14× | 1.09× | 0.78× | 0.67× | 0/0/0 | 0 | 0 | 11.32 | 12.56 |
| 11 | `highway_empirical_highd` | 4.579 | 3.826 | 4.252 | 3.619 | 3.779 | 0.56× | 0.44× | 0.47× | 0.50× | 0.55× | 0/0/0 | 0 | 0 | 16.08 | 12.63 |

### Perception Delay & Sensor Noise Sweep
Source: `evaluate_model_on_scenarios` with the four `ROBUSTNESS_CONFIGS` of `scripts/evaluate_sensor_robustness.py` (np.random.seed(42) before each condition). Cells: scenarios with ≥1 collision step / number of scenarios (total collision steps). The noise-/delay-aware AEB floor in `RLCity` is active for 6-D (Track A) models only; the baselines get no AEB.

| Condition | ACC | BCC | ACC+BCC | RL A | RL B | RL A mean jerk (m/s³) | RL B mean jerk (m/s³) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal (Ideal) | 1 / 11 (8) | 0 / 11 (0) | 0 / 11 (0) | 0 / 11 (0) | 0 / 11 (0) | 0.237 | 0.204 |
| Mild (1 dt / 100ms CAN) | 1 / 11 (51) | 0 / 11 (0) | 0 / 11 (0) | 0 / 11 (0) | 0 / 11 (0) | 0.573 | 0.577 |
| Moderate (2 dt / 200ms Latency) | 2 / 11 (129) | 2 / 11 (113) | 0 / 11 (0) | 0 / 11 (0) | 0 / 11 (0) | 0.843 | 0.987 |
| Severe (3 dt / 300ms Heavy) | 8 / 11 (883) | 3 / 11 (30) | 7 / 11 (478) | 3 / 11 (6) | 0 / 11 (0) | 1.756 | 1.357 |

### Real Human Drivers: Zhu et al. (2020) NGSIM I-80 Test Set (403 events)
Source: `dii/human_comparison/zhu_exact.py` (`rollout`, `metrics`) with the aggregation of `scripts/benchmark_td3_69.py`; the controller replaces the human follower, the lead replays the recorded lead speed. Collisions = gap < 0 m; near-crashes = front or rear gap < 0.5 m after 0.5 s.

| Controller | Collisions / 403 | Near-crashes | Mean Hw (s) | Median Hw (s) | P5 Hw (s) | P95 Hw (s) | Mean abs jerk (m/s³) | Min TTC (s) | Time TTC<3 s | Speed vs lead |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human (NGSIM data)** | 0 | 0 | 1.619 | 1.476 | 0.74 | 2.91 | 1.726 | 0.03 | 0.466% | 99.8% |
| **ACC** | 0 | 0 | 1.566 | 1.539 | 1.20 | 1.94 | 0.725 | 1.67 | 0.687% | 100.8% |
| **BCC** | 0 | 0 | 1.565 | 1.538 | 1.20 | 1.92 | 0.769 | 1.67 | 0.408% | 100.8% |
| **ACC+BCC** | 0 | 0 | 1.566 | 1.539 | 1.21 | 1.92 | 0.754 | 1.67 | 0.442% | 100.8% |
| **RL A** (TD3_74_T12) | 0 | 0 | 1.492 | 1.475 | 1.10 | 1.84 | 0.939 | 1.67 | 0.018% | 101.1% |
| **RL B** (TD3_76_T3) | 0 | 0 | 1.602 | 1.520 | 1.10 | 2.39 | 1.138 | 1.67 | 0.017% | 100.9% |

### Held-out evaluation

The 11 curated scenarios and the 403 Zhu NGSIM events were used for model selection, so the tables above are **not a test set**. A separate held-out evaluation ([`docs/heldout_report.md`](docs/heldout_report.md)) found that both champions had 0 collisions on 30 held-out scenarios outside the training distribution and used 22–26% less energy than ACC+BCC, but amplified speed oscillations by about 1.4× on random episodes: the string stability seen in the curated scenarios does not generalize.

### Figures

Regenerated by the same script. Track-suffixed files exist for both champions (`plots/*_track_a.png` = `TD3_74_T12`, `plots/*_track_b.png` = `TD3_76_T3`); the un-suffixed files are copies of the Track B versions, except `analytics_plot.png`, which is Track A because `evaluation/evaluate_analytics.py` only supports 6-D models.

* Per-scenario DII and component breakdown: [Track A](plots/dii_comparison_track_a.png) · [Track B](plots/dii_comparison_track_b.png)
* Peak s_f/X and CIVI_X per scenario: [Track A](plots/cut_in_vulnerability_track_a.png) · [Track B](plots/cut_in_vulnerability_track_b.png)
* Acceleration RMSE vs. both IDM references: [Track A](plots/idm_comparison_track_a.png) · [Track B](plots/idm_comparison_track_b.png)
* Leader stop/restart response of the 4 controllers: [Track A](plots/leader_stop_restart_comparison_track_a.png) · [Track B](plots/leader_stop_restart_comparison_track_b.png)
* Headless 4-controller run on data.csv: [Track A](plots/simulation_results_track_a.png) · [Track B](plots/simulation_results_track_b.png)
* Energy of the same headless run: [Track A](plots/energy_consumption_track_a.png) · [Track B](plots/energy_consumption_track_b.png)
* Training-environment rollout analytics (Track A only): [plots/analytics_plot_track_a.png](plots/analytics_plot_track_a.png)

![DII comparison (Track B, TD3_76_T3)](plots/dii_comparison_track_b.png)

![Cut-in vulnerability (Track B, TD3_76_T3)](plots/cut_in_vulnerability_track_b.png)

---

## 8. Interactive GUI Dashboard

Launch the graphical dashboard with:
```bash
python main.py
```

### Key GUI Features:
* **4-Way Side-by-Side Simulation**: Synchronously visualizes ACC, BCC, ACC+BCC, and RL (TD3) on a multi-lane circular highway track.
* **Scenario Dropdown**: Easily select any of the 11 curated operational scenarios or free-run simulation.
* **Visual Driver Color-Coding**: Scripted/erratic trailing vehicles are marked in Crimson Red (`#ef4444`), cautious IDM drivers in Amber (`#eab308`), and normal IDM drivers in Silver (`#94a3b8`).
* **Sensor Perception Controls**: Tune `sensor_delay` (s) and `sensor_noise` (m) in real-time in the sidebar.
* **11-Scenario Comprehensive Benchmark Results Treeview**: Displays DII, C1–C4 sub-indices, Rear Decoupling, Jerk, Flips/min, Wave ratio, Cut-In ratio ($\Xi = s_f / X$), Min Gap, and Collisions.
* **Live HUD Telemetry**: Real-time tiles showing instantaneous velocity, gap, acceleration, jerk, and live intuitiveness indicators.

---

## 9. Automated Verification Test Suite

Run the full automated test suite (48 unittest cases across 7 test modules, as counted by `unittest` discovery; `test_stop_and_resume.py`, `test_leader_stop_plot.py` and `test_diagnostics.py` are runnable diagnostic/plot scripts rather than discovered test cases):

```bash
python -m unittest discover -s tests
```

The last full runs recorded in `docs/track_A_report.md` and `docs/track_B_report.md` report 48 / 48 passing. The suite was not re-run when this README's results were regenerated (some tests rewrite files under `plots/` and `logs/`).

The test modules verify:
1. **X-Factor & Cut-In Metrics (`test_cut_in_metrics.py`)**: Kinematic envelope formulation, vector broadcasting, synthetic gap dilation, and controller ordering.
2. **Sensor Delay & Scenario 11 (`test_sensor_delay_and_highway_scenario.py`)**: Zero-delay identity, FIFO delay buffer lag, sensor noise perturbations, observation tensor integrity, and 4-controller execution on empirical highway trajectories.
3. **GUI Intuitiveness Dashboard (`test_gui_intuitiveness.py`)**: Live HUD telemetry tiles, Treeview column formatting, criteria verification, and error-handling resilience.
4. **Scenario Suite & Color Coding (`test_reckless_driver_color.py`)**: Scenario combobox population (11 scenarios + free sim) and human/erratic vehicle color assignment.
5. **Driver Intuitiveness Index (`test_driver_intuitiveness.py`)**: Five mathematical sub-indices, IDM reference generation, and scoring validity.
6. **Supervisory FSM (`test_supervisory_fsm.py`)**: FREE_CRUISE / CAR_FOLLOWING switching, hysteresis and 6-D/7-D observation handling.
7. **Scenario-Based Domain Randomization (`test_scenario_domain_randomization.py`)**: The 11 training archetypes, cut-in/out and tailgater injection.

Diagnostic scripts (run directly, not collected by `unittest`):
* **Stop & Resume (`test_stop_and_resume.py`)**: 15-vehicle stop-and-resume run of the RL policy inside its supervisory layer (Section 5.2.1).
* **Leader Stop Dynamics (`test_leader_stop_plot.py`)**: Leader stop/restart response of all 4 controllers (`plots/leader_stop_restart_comparison*.png`).
* **Diagnostics (`test_diagnostics.py`)**: Multi-speed sanity checks.
