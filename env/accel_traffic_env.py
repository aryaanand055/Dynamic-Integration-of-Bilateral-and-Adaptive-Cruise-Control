from stable_baselines3.common.vec_env import VecEnv
import numpy as np
from gymnasium import spaces
from simulation.city import City
from simulation.rl_city import RLCity

class AccelTrafficEnv(VecEnv):
    """
    Decentralized Multi-Agent Environment wrapping RLCity.
    Uses VecEnv interface so Stable-Baselines3 naturally trains
    a single parameter-shared policy across all cars.
    
    Key design choices:
    - Lead car (index 0) is NOT RL-controlled. It follows a randomized
      velocity profile each episode so follower cars learn to react.
    - Only follower cars (indices 1..N-1) are RL-controlled.
    - Simulation parameters are domain-randomized each episode for robustness.
    - Observations are normalized to roughly [-1, 1] for stable learning.
    """
    # Normalization constants for 6D Error-State Dynamic Coordinates (Canonical Modular FSM)
    # Features: [ego_accel, front_gap_err, front_rel_vel, back_gap_err, back_rel_vel, rel_gap_ratio_err]
    # At cruise equilibrium (gap=desired_gap, a=0, rel_v=0), ALL 6 features are IDENTICALLY 0.0.
    OBS_MEANS = np.zeros(6, dtype=np.float32)
    OBS_STDS  = np.array([2.0, 10.0, 4.0, 10.0, 4.0, 0.5], dtype=np.float32)

    # 7D Constants for backwards compatibility with legacy checkpoints
    OBS_MEANS_7D = np.zeros(7, dtype=np.float32)
    OBS_STDS_7D  = np.array([5.0, 2.0, 10.0, 4.0, 10.0, 4.0, 0.5], dtype=np.float32)

    # 9D Tier-3 Causal + Smooth Bilateral Observation Constants
    # Features 0..5: Canonical 6D error-state coordinates
    # Feature 6: Causal front-car acceleration estimate a_front_est ([-6.0, 4.0] m/s^2)
    # Feature 7: Causal closing-rate derivative dv_dot_est ([-8.0, 8.0] m/s^2)
    # Feature 8: Gated symmetric rear-consensus signal ([-4.0, 4.0] m/s, 0.0 on rear drop/brake)
    OBS_MEANS_9D = np.zeros(9, dtype=np.float32)
    OBS_STDS_9D  = np.array([2.0, 10.0, 4.0, 10.0, 4.0, 0.5, 2.5, 3.0, 1.5], dtype=np.float32)

    @staticmethod
    def _compute_x_env(ego_v, front_v, back_v, reaction_time, car_length=4.0, min_a=-5.0, min_gap=2.0):
        """Instantaneous kinematic cut-in envelope X = G_front_min + Le + G_rear_min (matching cut_in_metrics.py)."""
        ae = abs(float(min_a))
        af = ae * 0.7
        g_front_min = max(0.0, float(ego_v)) * reaction_time + ((float(front_v) - float(ego_v)) ** 2) / (2.0 * ae) + min_gap
        g_rear_min = max(0.0, float(back_v)) * reaction_time + ((float(back_v) - float(ego_v)) ** 2) / (2.0 * af) + min_gap
        return g_front_min + float(car_length) + g_rear_min

    def __init__(self, num_cars=15, max_steps=1000, obs_dim=6, seed=None):
        self.city = RLCity()
        self.dt = 0.1
        self.max_steps = max_steps  # 100 seconds at dt=0.1 by default
        self.current_step = 0
        self.num_cars = num_cars
        self.obs_dim = obs_dim
        self.rng = np.random.default_rng(seed)
        
        # Base simulation parameters (aligned with GUI defaults)
        self.base_params = {
            'kd': 0.9, 'kv': 0.5, 'kc': 0.4,
            'v_des': 15.0,
            'min_dis': 6.0,
            'reaction_time': 0.8,
            'max_a': 3.0,
            'min_a': -5.0,
            'max_v': 30.0,
            'min_v': 0.0,
        }
        
        # Current episode parameters (set during reset)
        self.sim_params = dict(self.base_params)
        
        # Lead car velocity profile for current episode
        self.lead_profile = []
        self.lead_profile_time = 0.0
        
        # Spaces for a SINGLE car (action = raw acceleration)
        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
        act_space = spaces.Box(
            low=np.float32(-5.0), 
            high=np.float32(5.0), 
            shape=(1,), 
            dtype=np.float32
        )
        
        # VecEnv treats each car as a separate "environment"
        # But we only train follower cars (num_cars - 1)
        self.num_rl_cars = self.num_cars - 1  # Exclude lead car
        super().__init__(self.num_rl_cars, obs_space, act_space)
        self.prev_accel = np.zeros(self.num_cars)
        self.prev_action = np.zeros(self.num_rl_cars, dtype=np.float32)
        self.action_deltas = np.zeros(self.num_rl_cars, dtype=np.float32)
        # Track collision state per car so penalty is one-time, not per-step
        self.in_collision = np.zeros(self.num_rl_cars, dtype=bool)
        
        # Load ALL custom lead profiles from CSV files for training
        self.custom_profiles = []
        self.highway_profiles = []
        import csv
        import os
        env_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.dirname(env_dir)
        csv_files = ["data/data.csv", "data/data1.csv", "data/data2.csv", "data/highway_traffic.csv"]
        for csv_file in csv_files:
            csv_path = os.path.join(project_dir, csv_file)
            if os.path.exists(csv_path):
                try:
                    profile = []
                    with open(csv_path, 'r') as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            t = float(row['time'])
                            v = float(row['velocity'])
                            profile.append((t, v))
                    if profile:
                        if "highway_traffic.csv" in csv_file:
                            self.highway_profiles.append(profile)
                        else:
                            self.custom_profiles.append(profile)
                        print(f"Loaded custom profile from {csv_file} ({len(profile)} points, "
                              f"{profile[0][1]:.1f}-{max(v for _,v in profile):.1f} m/s)")
                except Exception as e:
                    print(f"Could not load {csv_file}: {e}")
        print(f"Total custom profiles loaded: {len(self.custom_profiles)}, highway: {len(self.highway_profiles)}")
        
        # Load NGSIM I-80 empirical training events (Zhu 2020 trainSet.mat: 938 events)
        self.ngsim_train_profiles = []
        zhu_train_mat = os.path.join(project_dir, "dii", "human_comparison", "zhu2020_data", "trainSet.mat")
        if os.path.exists(zhu_train_mat):
            try:
                import scipy.io as sio
                cal_data = sio.loadmat(zhu_train_mat)['calibrationData'][:, 0]
                for ev in cal_data:
                    lead_speed = ev[:, 3]
                    prof = [(float(step * 0.1), float(v)) for step, v in enumerate(lead_speed)]
                    if len(prof) >= 50:
                        self.ngsim_train_profiles.append(prof)
                print(f"Loaded {len(self.ngsim_train_profiles)} NGSIM training profiles from trainSet.mat")
            except Exception as e:
                print(f"Could not load trainSet.mat: {e}")
        
        # Scenario-Conditioned Domain Randomization (SCDR) runtime state
        self.scenario_archetype = 'steady_cruise'
        self.cut_in_active = False
        self.cut_in_triggered = False
        self.cut_in_step = -1
        self.cut_in_gap = 0.0
        self.cut_in_vel_delta = 0.0
        
        self.cut_out_active = False
        self.cut_out_triggered = False
        self.cut_out_step = -1
        self.cut_out_gap_shift = 0.0
        
        self.tailgater_active = False
        self.tailgater_step = -1
        self.mixed_traffic_active = False
        self.rupture_active = False
        self.rupture_triggered = False
        self.rupture_step = -1
        self.training_progress = 0.0
        
    def seed(self, seed=None):
        """Re-seed the environment's internal random number generator."""
        self.rng = np.random.default_rng(seed)
        return [seed]

    def set_training_progress(self, progress):
        """Update training curriculum progress in [0.0, 1.0]."""
        self.training_progress = float(np.clip(progress, 0.0, 1.0))

    def _randomize_params(self):
        """Domain randomization: vary parameters around GUI defaults and curriculum-scale sensor delay/noise."""
        rng = self.rng
        progress = float(getattr(self, 'training_progress', 0.0))
        if progress < 0.35:
            tier_pairs = [
                (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0),
                (0.1, 0.05), (0.1, 0.10), (0.2, 0.15), (0.3, 0.40),
            ]
        else:
            tier_pairs = [
                (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0),
                (0.1, 0.10), (0.1, 0.15), (0.2, 0.25), (0.2, 0.25),
                (0.3, 0.40), (0.3, 0.45), (0.3, 0.50),
            ]
        sel_delay, sel_noise = tier_pairs[int(rng.integers(0, len(tier_pairs)))]

        self.sim_params = {
            'kd': rng.uniform(0.7, 1.1),
            'kv': rng.uniform(0.4, 0.7),
            'kc': rng.uniform(0.3, 0.5),
            'v_des': rng.uniform(12.0, 28.0),
            'min_dis': rng.uniform(5.0, 7.0),
            'reaction_time': rng.uniform(0.7, 1.0),
            'max_a': 3.0,
            'min_a': -5.0,
            'max_v': 35.0,
            'min_v': 0.0,
            'sensor_delay': float(sel_delay),
            'sensor_noise': float(sel_noise),
        }
    
    def _generate_lead_profile(self):
        """
        Generate a random velocity profile for the lead car.
        This creates realistic disturbances: cruise, brake, accelerate.
        """
        rng = self.rng
        profile = []
        t = 0.0
        v = self.sim_params['v_des']
        episode_duration = self.max_steps * self.dt  # 100 seconds
        
        while t < episode_duration:
            # Hold current velocity for a random duration
            hold_time = rng.uniform(5.0, 20.0)
            profile.append((t, v))
            t += hold_time
            
            if t >= episode_duration:
                break
            
            # Choose a new target velocity (realistic perturbation)
            event = rng.choice(['brake', 'accel', 'cruise'], p=[0.35, 0.30, 0.35])
            if event == 'brake':
                v_new = max(0.0, v - rng.uniform(3.0, 15.0))  # Allow complete stop
            elif event == 'accel':
                v_new = min(self.sim_params['max_v'] - 5, v + rng.uniform(3.0, 10.0))
            else:
                v_new = v  # Maintain speed with slight variation
                v_new += rng.uniform(-2.0, 2.0)
                v_new = max(0.0, min(self.sim_params['max_v'] - 5, v_new))  # Allow complete stop
            
            # Transition to new velocity over a short ramp
            ramp_time = rng.uniform(2.0, 5.0)
            profile.append((t, v))
            t += ramp_time
            v = v_new
            profile.append((t, v))
        
        # Ensure we end at the episode boundary
        profile.append((episode_duration, v))
        return profile

    def _generate_full_stop_profile(self):
        """
        Generate realistic multi-cycle stop-and-resume profiles:
        1. Cruise (8-14s at v_des)
        2. Smooth deceleration to 0.0 m/s (over 3-4.5s)
        3. Standstill hold (10-20s at 0.0 m/s)
        4. Re-launch & accelerate back to cruise speed (over 4-6s)
        5. Repeat or cruise to force models to master the full stop-and-resume transition
        """
        rng = self.rng
        v_init = self.sim_params['v_des']
        episode_duration = self.max_steps * self.dt  # 100 seconds
        profile = []
        t = 0.0
        
        while t < episode_duration:
            # Phase 1: Cruise
            t_cruise = rng.uniform(8.0, 14.0)
            profile.append((t, v_init))
            t += t_cruise
            if t >= episode_duration: break
            profile.append((t, v_init))
            
            # Phase 2: Decelerate to dead stop
            t_brake = rng.uniform(3.0, 4.5)
            t += t_brake
            if t >= episode_duration: break
            profile.append((t, 0.0))
            
            # Phase 3: Hold complete standstill
            t_hold = rng.uniform(10.0, 20.0)
            t += t_hold
            if t >= episode_duration: break
            profile.append((t, 0.0))
            
            # Phase 4: Resume and accelerate back to cruise speed
            t_launch = rng.uniform(4.0, 6.0)
            v_new = rng.uniform(12.0, self.sim_params['max_v'] - 5.0)
            t += t_launch
            if t >= episode_duration: break
            profile.append((t, v_new))
            v_init = v_new
            
        profile.append((episode_duration, v_init))
        return profile

    def _generate_wave_profile(self):
        """
        Generate sinusoidal / harmonic wave profile to train String Stability.
        v(t) = v_base + amplitude * sin(2 * pi * t / period)
        Forces follower vehicles to learn smooth damping of upstream speed waves.
        """
        rng = self.rng
        v_base = rng.uniform(12.0, 22.0)
        amp = rng.uniform(2.5, 4.5)
        period = rng.uniform(12.0, 22.0)
        episode_duration = self.max_steps * self.dt
        
        profile = []
        for t in np.arange(0.0, episode_duration + 0.5, 0.5):
            v_t = max(2.0, min(self.sim_params['max_v'] - 3.0, v_base + amp * np.sin(2.0 * np.pi * t / period)))
            profile.append((float(t), float(v_t)))
        self.sim_params['v_des'] = v_base
        return profile

    def _generate_speed_drop_profile(self):
        """
        Generate highway speed drop & recovery profile (e.g. 20 -> 6 -> 20 m/s).
        Tests deceleration shockwave dissipation and string-stable re-acceleration.
        """
        rng = self.rng
        v_high = rng.uniform(15.0, 25.0)
        v_low = rng.uniform(4.0, 8.0)
        t_cruise1 = rng.uniform(10.0, 18.0)
        t_ramp_down = rng.uniform(3.0, 5.0)
        t_hold_low = rng.uniform(15.0, 30.0)
        t_ramp_up = rng.uniform(4.0, 7.0)
        episode_duration = self.max_steps * self.dt
        
        t1 = t_cruise1
        t2 = t1 + t_ramp_down
        t3 = t2 + t_hold_low
        t4 = min(episode_duration, t3 + t_ramp_up)
        
        profile = [
            (0.0, v_high),
            (t1, v_high),
            (t2, v_low),
            (t3, v_low),
            (t4, v_high),
            (episode_duration, v_high)
        ]
        self.sim_params['v_des'] = v_high
        return profile

    def _generate_emergency_brake_profile(self):
        """
        Generate sudden high-speed emergency braking maneuver (e.g. 18-25 m/s down to 0 in 3.5-4.5s).
        Forces model to master collision-avoidance hard braking from highway speeds.
        """
        rng = self.rng
        v_high = rng.uniform(18.0, 25.0)
        t_cruise = rng.uniform(8.0, 15.0)
        t_brake = rng.uniform(3.0, 4.5)
        t_hold = rng.uniform(15.0, 25.0)
        episode_duration = self.max_steps * self.dt
        
        t1 = t_cruise
        t2 = t1 + t_brake
        t3 = min(episode_duration, t2 + t_hold)
        
        profile = [
            (0.0, v_high),
            (t1, v_high),
            (t2, 0.0),
            (t3, 0.0),
            (episode_duration, 0.0)
        ]
        self.sim_params['v_des'] = v_high
        return profile
    
    def _apply_lead_profile(self):
        """Apply the velocity profile to the lead car via the city's built-in mechanism."""
        self.city.lead_velocity_profile = self.lead_profile
        
    SCENARIO_ARCHETYPES = [
        'steady_cruise',                # 1. Steady Highway Cruise
        'urban_stop_and_go',            # 2. Urban Stop-and-Go (data.csv)
        'full_stop_queue',              # 3. Full Stop Queue & Re-launch (standstill hold)
        'lead_emergency_braking',       # 4. Emergency Hard Braking (-4.5 to -5.0 m/s²)
        'sinusoidal_wave',              # 5. Sinusoidal Traffic Waves (harmonic oscillation)
        'lead_cut_in',                  # 6. Dynamic Lead Cut-In (step-drop in gap)
        'lead_cut_out',                 # 7. Dynamic Lead Cut-Out (step-expansion in gap)
        'aggressive_tailgater',         # 8. Aggressive Rear Tailgater (squeeze stress)
        'speed_drop_recovery',          # 9. Highway Speed Drop & Recovery
        'mixed_idm_traffic',            # 10. Mixed Heterogeneous Traffic (Human IDM)
        'highway_empirical_highd',      # 11. Empirical High-Speed Highway Trajectory (highD)
        'ngsim_human_train',            # 12. NGSIM I-80 Real-World Driving Events (trainSet.mat)
        'internal_rupture',             # 13. Mid-Platoon Vehicle Emergency Brake Rupture (Sc. 9)
    ]

    ARCHETYPE_WEIGHTS = np.array([
        0.03,  # steady_cruise
        0.13,  # urban_stop_and_go
        0.07,  # full_stop_queue
        0.11,  # lead_emergency_braking
        0.13,  # sinusoidal_wave
        0.08,  # lead_cut_in
        0.09,  # lead_cut_out
        0.06,  # aggressive_tailgater
        0.04,  # speed_drop_recovery
        0.07,  # mixed_idm_traffic
        0.08,  # highway_empirical_highd
        0.05,  # ngsim_human_train
        0.06,  # internal_rupture
    ], dtype=np.float64)

    def reset(self, scenario_archetype=None):
        self.current_step = 0
        
        # Randomize parameters for this episode
        self._randomize_params()
        
        # Reset runtime dynamic disturbance flags
        self.cut_in_active = False
        self.cut_in_triggered = False
        self.cut_in_step = -1
        self.cut_in_gap = 0.0
        self.cut_in_vel_delta = 0.0
        
        self.cut_out_active = False
        self.cut_out_triggered = False
        self.cut_out_step = -1
        self.cut_out_gap_shift = 0.0
        
        self.tailgater_active = False
        self.tailgater_step = -1
        self.mixed_traffic_active = False
        self.rupture_active = False
        self.rupture_triggered = False
        self.rupture_step = -1

        rng = self.rng
        if scenario_archetype is not None and scenario_archetype in self.SCENARIO_ARCHETYPES:
            self.scenario_archetype = scenario_archetype
        else:
            probs = self.ARCHETYPE_WEIGHTS / np.sum(self.ARCHETYPE_WEIGHTS)
            self.scenario_archetype = str(rng.choice(self.SCENARIO_ARCHETYPES, p=probs))
            
        # Configure lead profile and dynamic triggers for the chosen archetype
        if self.scenario_archetype == 'steady_cruise':
            self.lead_profile = [
                (0.0, self.sim_params['v_des']),
                (self.max_steps * self.dt, self.sim_params['v_des'])
            ]
        elif self.scenario_archetype == 'urban_stop_and_go':
            if self.custom_profiles:
                idx = rng.integers(0, len(self.custom_profiles))
                self.lead_profile = self.custom_profiles[idx]
                max_v_in_profile = max(v for _, v in self.lead_profile)
                self.sim_params['v_des'] = max(max_v_in_profile, 5.0)
            else:
                self.lead_profile = self._generate_lead_profile()
        elif self.scenario_archetype == 'full_stop_queue':
            self.lead_profile = self._generate_full_stop_profile()
        elif self.scenario_archetype == 'lead_emergency_braking':
            self.lead_profile = self._generate_emergency_brake_profile()
        elif self.scenario_archetype == 'sinusoidal_wave':
            self.lead_profile = self._generate_wave_profile()
        elif self.scenario_archetype == 'lead_cut_in':
            self.lead_profile = [
                (0.0, self.sim_params['v_des']),
                (self.max_steps * self.dt, self.sim_params['v_des'])
            ]
            self.cut_in_active = True
            self.cut_in_step = int(rng.integers(150, 450))
            self.cut_in_gap = float(rng.uniform(4.0, 8.5))
            self.cut_in_vel_delta = float(rng.uniform(-2.5, 1.5))
        elif self.scenario_archetype == 'lead_cut_out':
            self.lead_profile = [
                (0.0, self.sim_params['v_des']),
                (self.max_steps * self.dt, self.sim_params['v_des'])
            ]
            self.cut_out_active = True
            self.cut_out_step = int(rng.integers(120, 400))
            self.cut_out_gap_shift = float(rng.uniform(18.0, 42.0))
        elif self.scenario_archetype == 'aggressive_tailgater':
            self.lead_profile = [
                (0.0, self.sim_params['v_des']),
                (self.max_steps * self.dt, self.sim_params['v_des'])
            ]
            self.tailgater_active = True
            self.tailgater_step = int(rng.integers(100, 300))
        elif self.scenario_archetype == 'speed_drop_recovery':
            self.lead_profile = self._generate_speed_drop_profile()
        elif self.scenario_archetype == 'mixed_idm_traffic':
            self.lead_profile = self._generate_wave_profile()
            self.mixed_traffic_active = True
        elif self.scenario_archetype == 'highway_empirical_highd':
            if self.highway_profiles:
                self.lead_profile = self.highway_profiles[0]
                max_v_in_profile = max(v for _, v in self.lead_profile)
                self.sim_params['v_des'] = max(max_v_in_profile, 5.0)
            elif self.custom_profiles:
                self.lead_profile = self.custom_profiles[-1]
            else:
                self.lead_profile = self._generate_lead_profile()
        elif self.scenario_archetype == 'ngsim_human_train':
            if self.ngsim_train_profiles:
                idx = rng.integers(0, len(self.ngsim_train_profiles))
                self.lead_profile = self.ngsim_train_profiles[idx]
                max_v_in_profile = max(v for _, v in self.lead_profile)
                self.sim_params['v_des'] = max(max_v_in_profile, 10.0)
            else:
                self.lead_profile = self._generate_lead_profile()
        elif self.scenario_archetype == 'internal_rupture':
            self.lead_profile = [
                (0.0, self.sim_params['v_des']),
                (self.max_steps * self.dt, self.sim_params['v_des'])
            ]
            self.rupture_active = True
            self.rupture_step = int(rng.integers(120, 350))
        else:
            self.lead_profile = self._generate_lead_profile()

        self.city.init(
            self.num_cars,
            self.sim_params['kd'],
            self.sim_params['kv'],
            self.sim_params['kc'],
            self.sim_params['v_des'],
            self.sim_params['max_v'],
            self.sim_params['min_v'],
            self.sim_params['min_dis'],
            self.sim_params['reaction_time'],
            2.0,  # headway_time
            self.sim_params['max_a'],
            self.sim_params['min_a'],
            2.0,  # min_gap
            self.dt,
            model='ACC',  # Base model for the lead car's heuristic fallback
            sensor_delay=self.sim_params.get('sensor_delay', 0.0),
            sensor_noise=self.sim_params.get('sensor_noise', 0.0),
            noise_seed=int(self.rng.integers(0, 2**31 - 1))
        )
        
        # Lead car (index 0): NOT RL-controlled, follows velocity profile
        self.city.cars[0].is_rl = False
        
        # Follower cars (index 1..N-1): RL-controlled by default
        for car in self.city.cars[1:]:
            car.is_rl = True
            car.rl_action = 0.0

        # Mixed traffic: randomly configure 1 or 2 follower cars as human IDM drivers
        if self.mixed_traffic_active and len(self.city.cars) > 3:
            num_humans = int(rng.choice([1, 2]))
            candidate_indices = list(range(2, len(self.city.cars) - 1))
            chosen = rng.choice(candidate_indices, size=min(num_humans, len(candidate_indices)), replace=False)
            for h_idx in chosen:
                h_car = self.city.cars[h_idx]
                h_car.is_human = True
                h_car.is_rl = False
                h_car.driver_type = 'HUMAN'
                h_car.color = '#10b981'
                h_car.human_profile = {
                    'a_max': float(rng.uniform(1.2, 2.2)),
                    'b': float(rng.uniform(1.5, 2.5)),
                    'T': float(rng.uniform(0.8, 1.6)),
                    's0': float(rng.uniform(2.5, 5.0)),
                    'delta': 4.0,
                    'v0': float(self.sim_params['v_des'])
                }
        
        # Apply the lead car's velocity profile
        self._apply_lead_profile()

        # On lead_cut_out episodes, stagger 3 downstream followers with +16..+26m initial excess gaps
        # so wide-gap closure is well-represented across velocities while preserving emergency-braking density.
        if self.scenario_archetype == 'lead_cut_out' and len(self.city.cars) > 10:
            road_len = self.city.roads[0].length if self.city.roads else 1000.0
            cum_shift = 0.0
            for idx in range(2, len(self.city.cars)):
                if idx in (3, 7, 11):
                    cum_shift += float(rng.uniform(16.0, 26.0))
                self.city.cars[idx].pos = (self.city.cars[idx].pos + cum_shift) % road_len
            self.city._perceived_cache = None
            
        self.prev_accel = np.zeros(self.num_cars)
        self.prev_action = np.zeros(self.num_rl_cars, dtype=np.float32)
        self.action_deltas = np.zeros(self.num_rl_cars, dtype=np.float32)
        self.in_collision = np.zeros(self.num_rl_cars, dtype=bool)
        return self._get_obs()

    def _trigger_cut_in(self):
        """
        Simulate an adjacent vehicle cutting in directly ahead of Car 1.
        Shifts Car 0's position closer to Car 1 to an insertion gap s_cut in [4.0, 8.5] m,
        and assigns an insertion velocity v_cut = v1 + delta_v.
        This injects an instantaneous downward step-discontinuity in Car 1's forward radar observation.
        """
        if len(self.city.cars) < 2:
            return
        road_length = self.city.roads[0].length if self.city.roads else 1000
        car1 = self.city.cars[1]
        car0 = self.city.cars[0]
        s_cut = self.cut_in_gap
        car0.pos = (car1.pos - s_cut - car0.length) % road_length
        car0.velocity = max(2.0, min(self.sim_params['max_v'] - 2.0, car1.velocity + self.cut_in_vel_delta))
        car0.acceleration = float(self.rng.uniform(-2.5, 0.5))
        self.cut_in_triggered = True

    def _trigger_cut_out(self):
        """
        Simulate the lead vehicle cutting out (departing into an exit or adjacent lane).
        Shifts Car 0's position forward by cut_out_gap_shift (35 to 55 m),
        instantly expanding Car 1's forward radar gap and testing smooth gap closure.
        """
        if len(self.city.cars) < 2:
            return
        road_length = self.city.roads[0].length if self.city.roads else 1000
        car0 = self.city.cars[0]
        car0.pos = (car0.pos - self.cut_out_gap_shift) % road_length
        car0.velocity = min(self.sim_params['max_v'] - 2.0, car0.velocity + 3.0)
        self.cut_out_triggered = True

    def _update_tailgater(self):
        """
        Simulates an aggressive trailing vehicle behind the platoon.
        Car N-1 surges forward at high velocity to apply forward squeeze pressure on follower cars.
        """
        if len(self.city.cars) < 3:
            return
        last_car = self.city.cars[-1]
        last_car.is_rl = False
        last_car.is_reckless = True
        last_car.color = '#ef4444'
        target_v = min(self.sim_params['max_v'], self.sim_params['v_des'] + 6.0)
        front_car = self.city.cars[-2]
        road_length = self.city.roads[0].length if self.city.roads else 1000
        cur_gap = (front_car.pos - last_car.pos - front_car.length) % road_length
        desired_min_buffer = 3.5
        if cur_gap < desired_min_buffer:
            acc = self.sim_params['min_a']
        elif cur_gap < desired_min_buffer + 6.0:
            v_cap = max(0.0, front_car.velocity + (cur_gap - desired_min_buffer) / 0.8)
            acc = min(self.sim_params['kc'] * (target_v - last_car.velocity), self.sim_params['kc'] * (v_cap - last_car.velocity))
        else:
            acc = self.sim_params['kc'] * (target_v - last_car.velocity)
        acc = max(self.sim_params['min_a'], min(self.sim_params['max_a'], acc))
        last_car.acceleration = acc

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        self.current_step += 1
        
        # Check dynamic mid-episode scenario triggers
        if self.cut_in_active and not self.cut_in_triggered and self.current_step >= self.cut_in_step:
            self._trigger_cut_in()
            
        if self.cut_out_active and not self.cut_out_triggered and self.current_step >= self.cut_out_step:
            self._trigger_cut_out()
            
        if self.tailgater_active and self.current_step >= self.tailgater_step:
            self._update_tailgater()

        if self.rupture_active and not self.rupture_triggered and self.current_step >= self.rupture_step:
            if len(self.city.cars) > 4:
                r_idx = 2
                r_car = self.city.cars[r_idx]
                t_now = round(self.city.step_count * self.dt, 3)
                v_now = float(r_car.velocity)
                t_stop = max(0.8, v_now / 4.5)
                self.city.car_velocity_profiles[r_idx] = [
                    (0.0, v_now),
                    (t_now, v_now),
                    (t_now + t_stop, 0.0),
                    (self.max_steps * self.dt + 10.0, 0.0),
                ]
                r_car.is_rl = False
                r_car.is_human = True
                r_car.driver_type = 'HUMAN'
                r_car.color = '#ef4444'
            self.rupture_triggered = True
            
        if hasattr(self, 'actions') and self.actions is not None:
            acts = np.array(self.actions).flatten()
        else:
            acts = np.zeros(self.num_rl_cars, dtype=np.float32)
        
        # Track effective clipped action rate of change (delta) to penalize chattering cleanly
        acts_eff = np.clip(acts[:self.num_rl_cars], self.sim_params['min_a'], self.sim_params['max_a'])
        self.action_deltas = np.abs(acts_eff - self.prev_action)
        self.prev_action = acts_eff.copy()
        
        # Save previous accelerations for jerk calculation in rewards
        self.prev_accel = np.array([c.acceleration for c in self.city.cars]) if self.city.cars else np.zeros(self.num_cars)
        
        # Apply RL actions to FOLLOWER cars only (indices 1..N-1), preserving human or reckless cars
        for i, car in enumerate(self.city.cars[1:]):
            if getattr(car, 'is_human', False) or getattr(car, 'is_reckless', False):
                car.is_rl = False
                continue
            if i < len(acts):
                car.is_rl = True
                car.rl_action = float(acts[i])
            
        self.city.run(self.dt)
        
        obs = self._get_obs()
        rewards = self._calculate_rewards()
        
        # We no longer terminate the episode early on a collision
        # to avoid punishing all cars for one car's mistake (Credit Assignment Problem).
        done = (self.current_step >= self.max_steps)
        
        global_collision = self._check_collision()
            
        dones = np.array([done] * self.num_rl_cars)
        infos = [{"collisions": 1 if global_collision else 0} for _ in range(self.num_rl_cars)]
        
        # Auto-reset logic required for VecEnv
        if done:
            terminal_obs = obs.copy()
            for i in range(self.num_rl_cars):
                infos[i]['terminal_observation'] = terminal_obs[i]
            obs = self.reset()
            
        return obs, rewards, dones, infos

    @classmethod
    def get_city_obs(cls, city, v_des=15.0, obs_dim=6):
        """
        Build normalized observations for FOLLOWER cars only (indices 1..N-1).
        Supports canonical 6D modular FSM observation and 7D legacy compatibility.
        6D Features: [ego_accel, front_gap_err, front_rel_vel, back_gap_err, back_rel_vel, rel_gap_ratio_err]
        7D Features: [vel_err, ego_accel, front_gap_err, front_rel_vel, back_gap_err, back_rel_vel, rel_gap_ratio_err]
        """
        cars = city.cars
        if not cars or len(cars) <= 1:
            return np.zeros((0, obs_dim), dtype=np.float32)
            
        road_length = city.roads[0].length if city.roads else 1000
        num_followers = len(cars) - 1
        obs_array = np.zeros((num_followers, obs_dim), dtype=np.float32)
        lead_car = cars[0]
        MAX_RADAR_RANGE = 70.0  # Max realistic radar sensing range in meters
        dt_sim = max(1e-3, float(getattr(city, 'dt', 0.1)))
        step_key = (getattr(city, 'step_count', 0), len(getattr(city, '_delay_buffer', [])))
        reaction_time_default = getattr(city, 'reaction_time', 0.8)

        perceived_states = city.get_perceived_car_states() if hasattr(city, 'get_perceived_car_states') else [(c.pos, c.velocity) for c in cars]
        
        for obs_idx, car in enumerate(cars[1:]):
            if getattr(car, 'has_exited', False):
                continue
            car_idx = obs_idx + 1
            ego_pos, ego_vel = perceived_states[car_idx]
            # Low-pass filter Feature 0 (ego_accel) using 2-step EWMA to eliminate 5 Hz discrete Nyquist limit-cycles
            prev_a = getattr(car, '_prev_acc', car.acceleration)
            ego_accel = float(0.50 * car.acceleration + 0.50 * prev_a)

            cars_same_road = [c for c in cars if c.current_road == car.current_road and c != car and not getattr(c, 'has_exited', False)]
            
            def gap_to(other):
                gap = (car.pos - other.pos) % road_length
                return gap if gap > 0 else float('inf')
                
            def gap_from(other):
                gap = (other.pos - car.pos) % road_length
                return gap if gap > 0 else float('inf')
                
            front_car = min(cars_same_road, key=gap_to, default=None) if cars_same_road else None
            back_car = min(cars_same_road, key=gap_from, default=None) if cars_same_road else None
            back_eff = back_car if (back_car and back_car != lead_car and not getattr(back_car, 'has_exited', False)) else None
            city._obs_dim = obs_dim

            if obs_dim != 9:
                ego_vel, front_gap_raw, front_vel, _, back_gap_cond, back_vel_cond = RLCity.condition_perception(
                    city, car, car_idx, front_car, back_eff, perceived_states, road_length, step_key, dt_sim, v_des_fallback=v_des
                )

            min_dis = getattr(city, 'min_dis', 6.0)
            reaction_time = getattr(city, 'reaction_time', 0.8)
            desired_gap = min_dis + ego_vel * reaction_time

            if front_car:
                if obs_dim == 9:
                    front_idx = cars.index(front_car)
                    front_pos, front_vel = perceived_states[front_idx]
                    front_gap = City.ring_gap(ego_pos, front_pos, front_car.length, road_length)
                else:
                    front_gap = front_gap_raw
                front_rel_vel = front_vel - ego_vel
            else:
                front_gap = MAX_RADAR_RANGE
                front_rel_vel = 0.0
                front_vel = v_des
            front_gap = min(front_gap, MAX_RADAR_RANGE)
            
            # Dynamic Kinematic Cushion: expands desired headway when rapidly closing in
            d_kinematic = (front_rel_vel ** 2) / (2.0 * 3.5) if front_rel_vel < -0.5 else 0.0
            effective_desired_gap = desired_gap + d_kinematic
            
            # Headway error: extend upper clip to +45m (+2.0 ratio) within canonical 6D so wide cut-in gaps stay visible
            raw_gap_err = front_gap - effective_desired_gap
            front_gap_err = float(np.clip(raw_gap_err, -15.0, 45.0))
            rel_gap_ratio_err = float(np.clip(raw_gap_err / max(effective_desired_gap, 1.0), -1.0, 2.0))
            
            # Bilateral Rear Car Sensing with Clean Decoupling:
            if obs_dim == 9:
                desired_back_gap = min_dis + (perceived_states[cars.index(back_car)][1] if back_car else ego_vel) * reaction_time
            else:
                desired_back_gap = min_dis + (back_vel_cond if back_eff else ego_vel) * reaction_time
            is_rear_decoupled = True
            is_rear_halted = False
            if back_eff:
                if obs_dim == 9:
                    back_idx = cars.index(back_car)
                    back_pos, back_vel = perceived_states[back_idx]
                    back_gap_raw = City.ring_gap(back_pos, ego_pos, car.length, road_length)
                else:
                    back_vel = back_vel_cond
                    back_gap_raw = back_gap_cond
                # Clean Decoupling: if rear car has halted or dropped far back, decouple to pure ACC following
                is_rear_halted = (back_vel < 2.0 and ego_vel > 4.5)
                is_rear_decoupled = (back_gap_raw > 45.0) or is_rear_halted
                if back_gap_raw <= MAX_RADAR_RANGE and not is_rear_decoupled:
                    back_gap = back_gap_raw
                    back_rel_vel = back_vel - ego_vel
                else:
                    back_gap = desired_back_gap
                    back_rel_vel = 0.0
            else:
                back_vel = ego_vel
                back_gap_raw = desired_back_gap
                back_gap = desired_back_gap
                back_rel_vel = 0.0
                
            back_gap_err = float(np.clip(back_gap - desired_back_gap, -15.0, 15.0))

            # Velocity-Gated Rear Bilateral Decoupling & Forward Clearance Gating:
            # If the rear follower is traveling at matching speed or falling back (back_rel_vel <= 0.2 m/s),
            # smoothly attenuate rear signals so calm/receding followers do not inject push-pull chatter.
            # CRITICAL SAFETY GATE: Evasion is permitted ONLY when the road ahead has ample open clearance.
            # If the front car is stopping, stopped, or rapidly closing in, rear signals are completely decoupled
            # so the vehicle never accelerates forward into stopped traffic!
            if back_car and not is_rear_decoupled:
                w_vel = 1.0 / (1.0 + np.exp(-(back_rel_vel - 0.40) / 0.15))
                w_dist = 1.0 / (1.0 + np.exp((back_gap_raw - 5.0) / 0.50))
                w_rear_threat = min(1.0, max(w_vel, w_dist))
                
                if front_car and (front_rel_vel < -0.4 or front_gap < 1.20 * effective_desired_gap or front_vel < 2.0):
                    w_front_clear = float(np.clip((front_gap - effective_desired_gap) / max(0.25 * effective_desired_gap, 1.0), 0.0, 1.0))
                    if front_rel_vel < -0.4 or front_vel < 2.0:
                        w_front_clear = 0.0
                else:
                    w_front_clear = 1.0
                    
                w_rear = w_rear_threat * w_front_clear
                back_gap_err = float(w_rear * back_gap_err)
                back_rel_vel = float(w_rear * back_rel_vel)
            
            if obs_dim == 7:
                # 7D Legacy: Adaptive Target Velocity blending
                if front_car and front_vel < v_des:
                    blend_start = effective_desired_gap
                    blend_end = max(effective_desired_gap * 2.5, 25.0)
                    if front_gap <= blend_start:
                        effective_v_des = front_vel
                    elif front_gap >= blend_end:
                        effective_v_des = v_des
                    else:
                        w = (front_gap - blend_start) / (blend_end - blend_start)
                        effective_v_des = (1.0 - w) * front_vel + w * v_des
                else:
                    effective_v_des = v_des
                vel_err = float(np.clip(ego_vel - effective_v_des, -10.0, 10.0))
                raw = np.array([vel_err, ego_accel, front_gap_err, front_rel_vel, back_gap_err, back_rel_vel, rel_gap_ratio_err], dtype=np.float32)
                obs_array[obs_idx] = (raw - cls.OBS_MEANS_7D) / (cls.OBS_STDS_7D + 1e-8)
            elif obs_dim == 9:
                # Tier 3 9D Observation: Canonical 6D + causal a_front_est + dv_dot_est + gated smooth rear consensus
                if front_car and front_gap < MAX_RADAR_RANGE:
                    a_front_est, dv_dot_est = RLCity.update_causal_front_deriv(
                        car, front_car, front_vel, front_rel_vel, step_key, dt_sim, front_gap=front_gap, use_alpha_beta=True
                    )
                    deriv_state = getattr(car, '_vel_deriv_state', None)
                    dv_hat = deriv_state[3] if deriv_state is not None else front_rel_vel
                    front_rel_vel_9d = float(0.60 * front_rel_vel + 0.40 * dv_hat)
                else:
                    a_front_est = 0.0
                    dv_dot_est = 0.0
                    front_rel_vel_9d = front_rel_vel

                smooth_rear_consensus = 0.0
                has_upstream_wave = (abs(a_front_est) >= 0.12) or (abs(front_rel_vel) >= 0.15) or (abs(raw_gap_err) >= 0.8)
                is_rear_receding_steady = (back_vel < ego_vel) and not has_upstream_wave
                if (
                    back_car is not None
                    and back_car != lead_car
                    and not getattr(back_car, 'has_exited', False)
                    and not is_rear_halted
                    and not is_rear_receding_steady
                    and back_gap_raw <= 32.0
                    and abs(back_vel - ego_vel) <= 1.5
                    and abs(back_gap_raw - desired_back_gap) <= 6.0
                    and front_car is not None
                    and front_vel >= 3.0
                    and front_gap >= 0.82 * effective_desired_gap
                    and front_rel_vel >= -0.8
                ):
                    w_bg = float(np.clip((32.0 - back_gap_raw) / 6.0, 0.0, 1.0))
                    w_bg_err = float(np.clip((6.0 - abs(back_gap_raw - desired_back_gap)) / 2.0, 0.0, 1.0))
                    w_bv = float(np.clip((1.5 - abs(back_vel - ego_vel)) / 0.4, 0.0, 1.0))
                    w_fg = float(np.clip((front_gap - 0.82 * effective_desired_gap) / max(0.18 * effective_desired_gap, 0.5), 0.0, 1.0))
                    w_fv = float(np.clip((front_rel_vel + 0.8) / 0.3, 0.0, 1.0))
                    w_smooth_rear = w_bg * w_bg_err * w_bv * w_fg * w_fv
                    smooth_rear_consensus = float(w_smooth_rear * np.clip(back_vel - ego_vel, -4.0, 4.0))

                raw = np.array([
                    ego_accel,
                    front_gap_err,
                    front_rel_vel_9d,
                    back_gap_err,
                    back_rel_vel,
                    rel_gap_ratio_err,
                    float(np.clip(a_front_est, -6.0, 4.0)),
                    float(np.clip(dv_dot_est, -8.0, 8.0)),
                    smooth_rear_consensus,
                ], dtype=np.float32)
                obs_array[obs_idx] = (raw - cls.OBS_MEANS_9D) / (cls.OBS_STDS_9D + 1e-8)
            else:
                # Canonical 6D Modular FSM observation:
                raw = np.array([ego_accel, front_gap_err, front_rel_vel, back_gap_err, back_rel_vel, rel_gap_ratio_err], dtype=np.float32)
                obs_array[obs_idx] = (raw - cls.OBS_MEANS) / (cls.OBS_STDS + 1e-8)
            
        return obs_array

    def _get_obs(self):
        """Build normalized observations using canonical get_city_obs."""
        return self.get_city_obs(self.city, self.sim_params['v_des'], obs_dim=self.obs_dim)

    def _calculate_rewards(self, return_breakdown=False):
        """
        Smooth, physically-convex reward function for follower cars (indices 1..N-1).
        Prioritizes collision avoidance, sweet-spot headway tracking, string stability,
        bilateral awareness, and comfort without erratic cliff-edges.
        """
        cars = self.city.cars
        rewards = np.zeros(self.num_rl_cars, dtype=np.float32)
        breakdowns = [] if return_breakdown else None
        if not cars:
            return (rewards, []) if return_breakdown else rewards
        
        road_length = self.city.roads[0].length if self.city.roads else 1000
        v_des = self.sim_params['v_des']
        max_a = self.sim_params['max_a']
        min_dis = self.sim_params['min_dis']
        reaction_time = self.sim_params['reaction_time']
        lead_car = cars[0]
        MAX_RADAR_RANGE = 70.0
        
        for obs_idx, car in enumerate(cars[1:]):
            car_idx = obs_idx + 1  # Actual index in self.city.cars
            cars_same_road = [c for c in cars if c.current_road == car.current_road and c != car]
            
            def gap_to(other):
                gap = (car.pos - other.pos) % road_length
                return gap if gap > 0 else float('inf')
            def gap_from(other):
                gap = (other.pos - car.pos) % road_length
                return gap if gap > 0 else float('inf')
                
            front_car = min(cars_same_road, key=gap_to, default=None) if cars_same_road else None
            back_car = min(cars_same_road, key=gap_from, default=None) if cars_same_road else None
            
            front_gap = City.ring_gap(car.pos, front_car.pos, front_car.length, road_length) if front_car else road_length
            h = float(front_gap / max(car.velocity, 0.5)) if front_car else 10.0
            
            desired_gap = min_dis + car.velocity * reaction_time
            v_rel_f = (front_car.velocity - car.velocity) if front_car else 0.0
            v_close = max(0.0, -v_rel_f)
            ttc = float(front_gap / max(v_close, 1e-3)) if v_close > 0.05 else float('inf')
            
            # Kinematic stopping buffer when closing in fast
            d_kinematic = (v_rel_f ** 2) / (2.0 * 3.5) if v_rel_f < -0.5 else 0.0
            effective_desired_gap = desired_gap + d_kinematic
            b_v_env = back_car.velocity if (back_car and back_car != lead_car) else car.velocity
            f_v_env = front_car.velocity if front_car else car.velocity
            x_env = self._compute_x_env(car.velocity, f_v_env, b_v_env, reaction_time, car.length)
            
            # === 1. COLLISION ===
            # Distinguish active collision (striking front car or braking into tailgater) from passive rear impact
            hit_front = getattr(car, 'just_collided_front', False)
            hit_rear = getattr(car, 'just_collided_rear', False)
            is_active_front_collision = (front_gap < 0.8) or hit_front
            is_fault_rear_collision = hit_rear and front_gap > desired_gap and car.acceleration < -1.5
            # Penalize allowing rear impact when open road was available ahead (failure to evade):
            is_passive_hit_with_open_buffer = hit_rear and not is_fault_rear_collision and front_gap > 1.2 * desired_gap and car.acceleration <= 0.2
            has_collided = is_active_front_collision or is_fault_rear_collision
            r_collision = 0.0
            if has_collided:
                r_collision = -60.0
                if not self.in_collision[obs_idx]:
                    r_collision -= 60.0  # -120 total on collision start
            elif is_passive_hit_with_open_buffer:
                r_collision = -30.0
            self.in_collision[obs_idx] = has_collided
            
            # === 2. SAFE HEADWAY TRACKING ===
            e_f = (front_gap - effective_desired_gap) / max(effective_desired_gap, 1.0)
            r_headway = 2.5 * np.exp(- (e_f / 0.35) ** 2)
            
            # Headway error restoring gradient:
            # When headway is tight (e_f < -0.05), strictly penalize positive acceleration
            if e_f < -0.05 and car.acceleration > 0.0:
                r_headway -= 4.0 * min(abs(e_f + 0.05) / 0.20, 2.5) * (car.acceleration / 1.0)
            # When headway is wide (e_f > 0.10), penalize unnecessary braking
            elif e_f > 0.10 and car.acceleration < 0.0 and v_rel_f >= -0.2:
                r_headway -= 2.0 * min((e_f - 0.10) / 0.30, 2.0) * (abs(car.acceleration) / 1.0)

            # Progressive safety danger boundary (preserves smooth cruise equilibrium)
            r_danger = 0.0
            if front_gap < 3.5:
                r_danger = -25.0 * (((3.5 - max(front_gap, 0.0)) / 3.5) ** 2) - 15.0
            elif front_gap < 0.70 * desired_gap:
                r_danger = -5.0 * (((0.70 * desired_gap - front_gap) / (0.70 * desired_gap)) ** 2)
                
            # === 3. RELATIVE VELOCITY, PROACTIVE DECELERATION & STRING STABILITY DAMPING ===
            r_v_match = 2.0 * np.exp(- (v_rel_f / 0.8) ** 2)
            if v_rel_f < -0.2 and car.acceleration > (front_car.acceleration if front_car else 0.0):
                r_v_match -= 2.0 * min((-v_rel_f - 0.2) / 1.0, 3.0)
            
            # Equilibrium Damping: if headway error is small (|e_f| < 0.15), strongly reward v_rel_f == 0.0
            if abs(e_f) < 0.15:
                r_v_match += 2.0 * np.exp(- (v_rel_f / 0.4) ** 2)
            
            # Proactive Approach Deceleration:
            # When closing in (v_rel_f < -0.3), compressed (e_f < -0.08), or lead braking hard, provide continuous kinematic target
            r_approach_decel = 0.0
            lead_hard_braking = bool(front_car and front_car.acceleration < -1.0 and front_gap < 2.2 * effective_desired_gap)
            if (v_rel_f < -0.3 or e_f < -0.08 or lead_hard_braking) and front_gap < 3.0 * effective_desired_gap:
                a_lead_ff = 0.65 * min(0.0, front_car.acceleration) if (front_car and front_gap < 2.2 * effective_desired_gap) else 0.0
                target_decel = min(0.0, 1.2 * v_rel_f + 2.0 * min(e_f, 0.0) + a_lead_ff)
                target_decel = max(-4.8, min(-0.3, target_decel))
                if car.acceleration <= target_decel + 0.35:
                    r_approach_decel = 4.5 * np.exp(- ((car.acceleration - target_decel) / 0.8) ** 2)
                else:
                    r_approach_decel = -6.0 * min((car.acceleration - target_decel) / 1.0, 4.5)

            # Asymmetric damping: if closing in fast on front vehicle (v_rel_f < -0.3)
            r_closing_damp = 0.0
            if v_rel_f < -0.3 and front_gap < 2.5 * effective_desired_gap:
                if front_car and car.acceleration > front_car.acceleration:
                    r_closing_damp = -2.5 * min(((-v_rel_f - 0.3) / 1.5) ** 2, 4.0)
                
            # === 3b. TIME-TO-COLLISION (TTC) & DRAC SAFETY BARRIER (Claude ~4:1 Safety Ratio) ===
            r_ttc = 0.0
            r_drac = 0.0
            if front_car and ttc < 4.2:
                # Quadratic TTC safety barrier:
                r_ttc = -6.5 * (((4.2 - ttc) / 4.2) ** 2)
                
                # DRAC (Deceleration Rate to Avoid a Collision) under-braking penalty:
                # a_req = - (v_close²) / (2 * (gap - s0))
                s0 = min_dis
                buffer = max(front_gap - s0, 0.5)
                a_req = - (v_close ** 2) / (2.0 * buffer)
                if front_car and front_car.acceleration < -1.5:
                    a_req = min(a_req, front_car.acceleration - 0.2)
                a_req = max(-5.0, min(0.0, a_req))
                
                # Penalize under-braking (a > a_req):
                r_drac = -3.8 * max(0.0, car.acceleration - a_req)

            r_safety_brake = r_ttc + r_drac
            is_emergency = (
                (ttc < 2.8) or
                (front_gap < min_dis and v_close > 0.1) or
                (front_gap < 1.0 * min_dis) or
                (v_close > 1.5 and front_gap < 1.5 * effective_desired_gap) or
                (front_car and front_car.acceleration < -1.85 and front_gap < 2.2 * effective_desired_gap)
            )

            # String Stability: smooth margin-gated wave attenuation (continuous from 0.85 * desired_gap when safe & not fast closing)
            r_string = 0.0
            if front_car and not is_emergency and ttc >= 3.6 and v_rel_f >= -0.6 and front_gap < 3.0 * effective_desired_gap:
                w_string = float(np.clip((front_gap - 0.85 * desired_gap) / max(0.35 * desired_gap, 1.0), 0.0, 1.0))
                if w_string > 0.0:
                    if front_car.acceleration < -0.15:
                        target_decel = front_car.acceleration
                        if car.acceleration < target_decel - 0.10:
                            r_string -= w_string * 4.5 * min(((target_decel - 0.10 - car.acceleration) / 0.65) ** 2, 3.0)
                        elif abs(car.acceleration - target_decel) <= 0.35:
                            r_string += w_string * 2.0 * np.exp(- ((car.acceleration - target_decel) / 0.35) ** 2)
                    elif front_car.acceleration > 0.15 and front_gap <= 1.75 * desired_gap and car.acceleration > front_car.acceleration + 0.15:
                        r_string -= w_string * 2.8 * min(((car.acceleration - front_car.acceleration - 0.15) / 0.65) ** 2, 2.5)
                    elif front_car.acceleration > 0.25 and 0.90 * desired_gap <= front_gap <= 1.75 * desired_gap:
                        r_string += w_string * 1.6 * np.exp(- ((car.acceleration - front_car.acceleration) / 0.45) ** 2)
                    if front_car.acceleration <= 0.10 and front_gap <= 1.75 * desired_gap and v_rel_f <= 2.5:
                        crest_cap = max(0.15, front_car.acceleration + 0.15)
                        if car.acceleration > crest_cap:
                            r_string -= w_string * 3.0 * min(((car.acceleration - crest_cap) / 0.65) ** 2, 2.5)
                    if front_car.acceleration <= 0.0 and v_rel_f <= 0.5 and front_gap <= 1.75 * desired_gap and car.acceleration > 0.0:
                        r_string -= w_string * 2.8 * min((car.acceleration / 0.50) ** 2, 2.5)
                
            # Anti-Panic Braking: penalize harsh braking ONLY when headway is safe AND NOT closing in!
            r_panic_brake = 0.0
            if not is_emergency and front_gap > effective_desired_gap and v_rel_f >= -0.3 and car.acceleration < -1.8:
                r_panic_brake = -3.5 * min(((-car.acceleration - 1.8) / 1.5) ** 2, 4.0)
                
            # === 4. SPEED TRACKING, CUT-IN ENVELOPE & EQUILIBRIUM PROGRESS ===
            # Allow capped catch-up overspeed starting continuously at h > 1.35s (fade out at decelerating wave crests)
            gap_ratio_cur = (front_gap / max(desired_gap, 1.0)) if front_car else 1.0
            if front_car:
                w_crest_ok = float(np.clip((front_car.acceleration + 0.45) / 0.45, 0.0, 1.0)) if gap_ratio_cur <= 1.85 else 1.0
                w_catchup = (float(np.clip((h - 1.35) / 0.65, 0.0, 1.0)) * w_crest_ok) if ttc > 3.5 else 0.0
                urban_catchup_scale = min(1.0, car.velocity / 12.0) if front_gap <= 1.65 * desired_gap else 1.0
                base_v = min(v_des, front_car.velocity)
                target_v = min(self.sim_params.get('max_v', 30.0), base_v + 3.0 * w_catchup * urban_catchup_scale)
            else:
                w_crest_ok = 1.0
                target_v = v_des
                
            v_err = (car.velocity - target_v) / max(target_v, 1.0)
            r_speed = 2.0 * np.exp(- (v_err / 0.15) ** 2)
            
            # Anti-overshoot damping: penalize positive acceleration ONLY when exceeding allowed target velocity
            if car.velocity > target_v + 0.2 and car.acceleration > 0.0:
                r_speed -= 2.0 * min((car.velocity - target_v) / 1.0, 2.5) * (car.acceleration / 1.0)
            
            # Linear speed tracking penalty: active only when open road ahead (front_gap >= 60.0 or front_car is None)
            r_speed_linear = 0.0
            if front_car is None or front_gap >= 60.0:
                r_speed_linear = -1.5 * abs(v_err)
            
            # Continuous Headway Catch-Up & Cut-In Kinematic Envelope (X) Protection:
            r_hw_catchup = 0.0
            r_cut_in_x = 0.0
            r_lag = 0.0
            r_catchup = 0.0
            if front_car and ttc > 3.5 and front_gap > 0.88 * x_env:
                r_cut_in_x = -3.8 * min(3.5, ((front_gap - 0.88 * x_env) / 9.0) ** 2)
                if car.acceleration < 0.0:
                    r_cut_in_x -= 4.0 * min(abs(car.acceleration), 3.0)
            if front_car and (h > 1.40 or gap_ratio_cur > 1.35) and ttc > 3.5:
                r_hw_catchup = -1.5 * w_crest_ok * (min(1.0, max((h - 1.40) / 1.20, (gap_ratio_cur - 1.35) / 0.65)) ** 2)
                # Suppress catch-up throttle bonus when already closing fast (v_rel_f < -0.4) unless gap is very wide (> 1.85 * desired)
                w_close_ok = 1.0 if gap_ratio_cur > 1.85 else float(np.clip((v_rel_f + 0.9) / 0.9, 0.0, 1.0))
                w_cu_eff = w_crest_ok * w_close_ok
                # Continuous smooth eco-acceleration reward toward gap closure (suppressed at decelerating wave crests / active closing)
                if car.acceleration > 0.0:
                    r_catchup = w_cu_eff * 3.5 * np.exp(- ((car.acceleration - 1.25) / 0.70) ** 2)
                elif car.acceleration <= -0.05 and w_cu_eff > 0.5:
                    r_catchup = -3.5 * w_cu_eff * min(abs(car.acceleration), 3.0)
            elif e_f > 0.15 and v_rel_f >= -0.2:
                r_lag = -1.2 * min(e_f - 0.15, 2.5)
            
            # Anti-stall: penalize sitting near 0 m/s when open road is available
            r_stall = 0.0
            if car.velocity < 3.0 and target_v > 8.0 and front_gap > effective_desired_gap:
                r_stall = -4.0 * (1.0 - car.velocity / 3.0)
                
            # === 4b. EMPIRICAL IDM HUMAN-DRIVER HEADWAY ALIGNMENT ===
            # Anchored inside the X cut-in envelope to reinforce smooth naturalistic headways
            r_human = 0.0
            if front_car and not is_emergency and car.velocity > 3.0 and abs(v_rel_f) < 1.0:
                s_idm = min(min_dis + car.velocity * 0.85, 0.90 * x_env)
                gap_err_idm = front_gap - s_idm
                r_human = 1.2 * np.exp(- ((gap_err_idm / 4.0) ** 2))
                
            # === 5. STANDSTILL QUEUE-PACKING & HEADWAY PRECISION ===
            # Applies ONLY when front car is stationary/crawling AND ego is stopping/stopped!
            r_standstill_gap = 0.0
            r_premature_stop = 0.0
            if front_car and front_car.velocity <= 0.2 and car.velocity <= 1.0:
                if front_gap >= (min_dis - 0.5) and front_gap <= (min_dis + 1.2):
                    r_standstill_gap = 2.5
                elif front_gap > (min_dis + 1.2):
                    gap_excess = front_gap - (min_dis + 1.2)
                    r_standstill_gap = -2.0 * min((gap_excess / 5.0) ** 2, 2.5)
                elif front_gap < (min_dis - 0.5):
                    gap_deficit = (min_dis - 0.5) - front_gap
                    r_standstill_gap = -4.0 * min((gap_deficit / 2.0) ** 2, 4.0)
                    
                if car.velocity < 0.2 and front_gap > min_dis + 2.0:
                    r_premature_stop = -2.5 * min((front_gap - (min_dis + 2.0)) / min_dis, 2.0)

            # === 5b. STANDSTILL AUTO-HOLD & DRIVE-OFF LAUNCH REGULATION ===
            r_standstill_hold = 0.0
            r_launch = 0.0
            
            # Condition A: Platoon Queue Standstill (Both lead and ego are at rest)
            if front_car and front_car.velocity <= 0.25 and car.velocity <= 0.25:
                if front_gap <= effective_desired_gap * 1.5:
                    # Vehicle is queued behind stationary traffic:
                    # Strongly reward holding zero acceleration (holding brake, a = 0.0)
                    r_standstill_hold = 2.5 * np.exp(- (car.acceleration / 0.25) ** 2)
                    if car.acceleration > 0.1:
                        # Penalize creeping forward into stopped traffic
                        r_standstill_hold -= 4.0 * (car.acceleration / 1.0)
                    elif car.acceleration < -0.2:
                        # Penalize unnecessary harsh brake chatter while already stationary
                        r_standstill_hold -= 1.5 * abs(car.acceleration)

            # Condition B: Drive-Off Launch (Ego near rest, but traffic ahead is departing)
            elif car.velocity <= 2.0 and front_car and (front_car.velocity > 0.35 or front_gap > min_dis + 1.0):
                # Safe headway buffer check: lead vehicle is moving away and gap is safe (>= 3.5m)
                if front_gap >= 3.5 and v_rel_f >= 0.0:
                    if car.acceleration < 0.0:
                        # Strictly penalize braking/hesitation when front car is pulling away
                        r_launch = -5.0 * min(abs(car.acceleration), 3.0)
                    elif car.acceleration <= 0.15:
                        # Penalize sluggish hesitation / dead-band trap
                        r_launch = -3.0
                    else:
                        # Reward smooth, energy-efficient positive launch acceleration centered at 1.1 m/s²
                        target_launch_a = 1.1
                        r_launch = 4.0 * np.exp(- ((car.acceleration - target_launch_a) / 0.5) ** 2)
                        if car.acceleration > 1.5:
                            r_launch -= 2.0 * ((car.acceleration - 1.5) / 0.5) ** 2

            # Open-road hesitation: penalize phantom braking when open road is clear ahead
            r_open_road_hesitation = 0.0
            if front_gap > effective_desired_gap + 2.0 and v_rel_f >= -0.2 and car.velocity < v_des:
                if car.acceleration < 0.0:
                    r_open_road_hesitation = -4.0 * min(abs(car.acceleration) / 1.5, 3.0)

            # Tail car (boundary vehicle) compensation
            is_tail_car = (back_car is None or back_car == lead_car)
            if is_tail_car:
                r_headway *= 1.25

            # === 6. BCC BILATERAL REAR AWARENESS & DECOUPLED DYNAMICS ===
            r_bcc = 0.0
            r_bcc_tailgate = 0.0
            r_bcc_damp = 0.0
            r_bcc_consensus = 0.0
            back_gap_raw = float('inf')
            e_b = float('inf')
            if back_car and back_car != lead_car:
                back_gap_raw = City.ring_gap(back_car.pos, car.pos, car.length, road_length)
                if back_gap_raw <= MAX_RADAR_RANGE:
                    desired_back_gap = min_dis + back_car.velocity * reaction_time
                    e_b = (back_gap_raw - desired_back_gap) / max(desired_back_gap, 1.0)
                    
                    # 1. Rear tailgating buffer: smooth continuous sigmoid threat weighting (eliminates Scenario 8 rear hits)
                    v_closing_rear = back_car.velocity - car.velocity
                    threat_vel = 1.0 / (1.0 + np.exp(-(v_closing_rear - 0.35) / 0.15)) if v_closing_rear > 0.1 else 0.0
                    threat_dist = 1.0 / (1.0 + np.exp((e_b + 0.20) / 0.10)) if e_b < -0.10 else 0.0
                    tailgate_threat = min(1.0, max(threat_vel, threat_dist))
                    is_dangerous_tailgater = tailgate_threat > 0.40
                    if tailgate_threat > 0.05:
                        r_bcc_tailgate = -2.5 * tailgate_threat * min(abs(min(e_b, 0.0)) + max(0.0, v_closing_rear / 2.0), 3.0)
                        # Directional Evasion: When tailgated and front road is clear, penalize unnecessary braking
                        if car.acceleration < 0.0 and front_gap > effective_desired_gap:
                            r_bcc_tailgate -= 6.0 * tailgate_threat * (1.0 + abs(car.acceleration))
                        
                        # Active Forward Evasion into open forward buffer:
                        if front_gap > 1.20 * effective_desired_gap:
                            target_relief_a = min(2.2, max(0.8, v_closing_rear * 0.7))
                            if car.acceleration >= target_relief_a - 0.4:
                                r_bcc_tailgate += 4.0 * tailgate_threat * np.exp(- ((car.acceleration - target_relief_a) / 0.6) ** 2)
                            else:
                                r_bcc_tailgate -= 4.0 * tailgate_threat * min((target_relief_a - car.acceleration) / 1.0, 3.0)
                        
                    # 2. Bilateral wave attenuation & consensus with smooth Gaussian headway envelope:
                    # Decouples when rear vehicle drops back (> 45m) or halts, stays smooth during waves
                    if car.velocity > 3.0 and back_car.velocity > 2.5 and abs(e_b) < 0.8:
                        w_eb = float(np.exp(- (e_b / 0.45) ** 2))
                        r_bcc_damp = -w_eb * 1.0 * min(((back_car.velocity - car.velocity) / 2.0) ** 2, 2.0)
                        v_bilateral_target = 0.5 * (front_car.velocity + back_car.velocity) if front_car else car.velocity
                        r_bcc_consensus = w_eb * 1.5 * np.exp(- (((car.velocity - v_bilateral_target) / 1.5) ** 2))
                        
                    r_bcc = r_bcc_tailgate + r_bcc_damp + r_bcc_consensus
                        
            # === 7. SMOOTHNESS, ACTION-RATE & ZERO-ACCELERATION EQUILIBRIUM BIAS ===
            delta_a = car.acceleration - self.prev_accel[car_idx]
            r_jerk = -1.7 * ((delta_a / 1.0) ** 2)
            act_delta = self.action_deltas[obs_idx] if obs_idx < len(self.action_deltas) else 0.0
            r_act_delta = -2.1 * ((act_delta / 0.8) ** 2)
            
            # Continuous anti-hunting sign-flip penalty (suppresses micro-crossings below DII 0.10 threshold)
            flip_prod = -(car.acceleration * self.prev_accel[car_idx])
            r_flip = (-3.0 / (1.0 + np.exp(-((flip_prod - 0.0022) / 0.0018)))) if flip_prod > 0.0 else 0.0
            
            # Gating: smooth discount when braking into rapid closure / lead braking OR accelerating to close wide open gaps;
            # keep 100% comfort penalty during calm steady/wave following (highD & sinusoidal stability).
            is_tailgated_evasion = (is_dangerous_tailgater and front_gap > 1.25 * effective_desired_gap) if 'is_dangerous_tailgater' in locals() else False
            is_comfort_discounted = (
                (ttc < 2.6) or (front_gap < min_dis)
                or (front_car and front_car.acceleration < -2.2 and front_gap < 2.2 * effective_desired_gap)
                or is_tailgated_evasion
            )
            if is_comfort_discounted:
                r_jerk *= 0.10
                r_act_delta *= 0.10
                r_flip = 0.0
                r_panic_brake = 0.0
                r_string = 0.0
                r_closing_damp = 0.0
            elif front_car and car.acceleration < self.prev_accel[car_idx]:
                w_ttc = float(np.clip((4.5 - ttc) / 2.2, 0.0, 1.0))
                w_close = float(np.clip((-v_rel_f - 0.50) / 1.25, 0.0, 1.0)) if v_rel_f < -0.50 else 0.0
                w_lead_brake = (
                    float(np.clip((-front_car.acceleration - 1.0) / 1.5, 0.0, 1.0))
                    * float(np.clip((2.5 * effective_desired_gap - front_gap) / max(effective_desired_gap, 1.0), 0.0, 1.0))
                ) if front_car.acceleration < -1.0 else 0.0
                w_safety_brake = max(w_ttc, 0.85 * w_close, w_lead_brake)
                if w_safety_brake > 0.0:
                    r_jerk *= (1.0 - 0.85 * w_safety_brake)
                    r_act_delta *= (1.0 - 0.85 * w_safety_brake)
                    r_flip *= (1.0 - w_safety_brake)
            elif front_car and ttc > 3.5 and car.acceleration > 0.0 and car.acceleration <= 2.2:
                w_gap_open = float(np.clip((gap_ratio_cur - 1.25) / 0.45, 0.0, 1.0))
                w_depart = float(np.clip((v_rel_f - 0.30) / 1.50, 0.0, 1.0)) if gap_ratio_cur > 1.15 else 0.0
                w_catchup_trans = max(w_gap_open, w_depart)
                if w_catchup_trans > 0.0:
                    r_jerk *= (1.0 - 0.80 * w_catchup_trans)
                    r_act_delta *= (1.0 - 0.80 * w_catchup_trans)
                    r_flip *= (1.0 - w_catchup_trans)

            # Smooth Gaussian Equilibrium Bias (eliminates abrupt box cliff causing highD dither)
            w_eq = float(np.exp(- (e_f / 0.18) ** 2 - (v_rel_f / 0.45) ** 2 - (v_err / 0.12) ** 2))
            is_standstill_rest = (car.velocity <= 0.25 and (front_car is None or front_car.velocity <= 0.25))
            w_rest = 1.0 if is_standstill_rest else w_eq
            r_accel = w_rest * (1.0 * np.exp(- (car.acceleration / 0.35) ** 2) - 0.2 * ((car.acceleration / 2.0) ** 2))
            r_cruise_lock = 3.5 * w_eq * np.exp(- (car.acceleration / 0.15) ** 2)

            # === 8. ENERGY EFFICIENCY (Traction power & Continuous Headway Taper) ===
            r_energy = 0.0
            r_eco_accel = 0.0
            w_energy = 1.0
            is_launching = (r_launch != 0.0)
            is_catching_up = (r_catchup != 0.0 or r_hw_catchup != 0.0 or r_cut_in_x != 0.0)
            if not is_emergency:
                p_pos = max(0.0, car.acceleration * car.velocity)
                p_rated = max_a * max(v_des, 10.0)
                p_norm = p_pos / p_rated
                
                # Continuous Energy Taper aligned between 1.25s and 1.75s so eco smooths without risking X breach
                w_energy = float(np.clip((1.75 - h) / (1.75 - 1.25), 0.0, 1.0))
                is_slow_surge = (car.velocity < 12.0 and car.acceleration > 0.95 and front_gap <= 0.88 * x_env and not is_tailgated_evasion)
                w_energy_eff = max(w_energy, 0.80) if is_slow_surge else w_energy
                
                # Quadratic traction power penalty (flattens loss landscape, enforces gliding):
                r_energy = w_energy_eff * (-0.38 * p_norm - 0.28 * (p_norm ** 2))

                # Non-emergency positive acceleration cap (suppress unnecessary high-acceleration surges, including urban low-speed stop-and-go)
                if is_slow_surge:
                    r_eco_accel = w_energy_eff * (-1.45 * (((car.acceleration - 0.95) / 0.55) ** 2))
                elif not (is_launching or is_catching_up or is_tailgated_evasion) and car.acceleration > 1.3:
                    r_eco_accel = w_energy * (-1.0 * (((car.acceleration - 1.3) / 0.7) ** 2))

            # === 9. ECO-COASTING / GLIDE REGULATION ===
            r_coast = 0.0
            if not is_emergency and v_rel_f < -0.2 and front_gap > 1.10 * effective_desired_gap:
                if -0.7 <= car.acceleration <= 0.05:
                    # Reward natural rolling deceleration / glide when closing in
                    r_coast = 1.0 * np.exp(- ((car.acceleration + 0.25) / 0.30) ** 2)
                elif car.acceleration > 0.10:
                    # Penalize accelerating toward a slower vehicle ahead
                    r_coast = -1.5 * min(car.acceleration / 0.8, 2.0)
                
            # =========================================================================
            # THE 8 MODULAR REWARD GROUPS
            # =========================================================================
            # 1. Safety & Collision Avoidance
            R_safety = r_collision + r_danger + r_safety_brake

            # 2. Headway Tracking & Gap Regulation
            R_headway = r_headway + r_hw_catchup + r_cut_in_x + r_lag + r_catchup + r_open_road_hesitation + r_human

            # 3. Velocity Tracking & Smooth Progression
            R_velocity = r_v_match + r_approach_decel + r_closing_damp + r_speed + r_speed_linear + r_stall

            # 4. String Stability & Wave Damping
            R_string = r_string + r_panic_brake

            # 5. Standstill Auto-Hold, Queue Packing & Launch
            R_standstill = r_standstill_gap + r_premature_stop + r_standstill_hold + r_launch

            # 6. Bilateral Multi-Agent Coupling (BCC)
            R_bilateral = r_bcc

            # 7. Passenger Comfort & Action Smoothness
            R_comfort = r_accel + r_jerk + r_act_delta + r_flip + r_cruise_lock

            # 8. Energy Efficiency & Eco Dynamics
            R_energy = r_energy + r_eco_accel + r_coast

            # Total Composite Reward: Direct algebraic sum of the 8 canonical objectives
            rewards[obs_idx] = (
                R_safety +
                R_headway +
                R_velocity +
                R_string +
                R_standstill +
                R_bilateral +
                R_comfort +
                R_energy
            )

            if return_breakdown:
                breakdowns.append({
                    'car_idx': car_idx,
                    'inputs': {
                        'v_ego': float(car.velocity),
                        'a_cmd': float(car.acceleration),
                        'front_gap': float(front_gap),
                        'desired_gap': float(desired_gap),
                        'effective_desired_gap': float(effective_desired_gap),
                        'v_rel_f': float(v_rel_f),
                        'v_lead': float(front_car.velocity) if front_car else 0.0,
                        'a_lead': float(front_car.acceleration) if front_car else 0.0,
                        'back_gap': float(back_gap_raw) if (back_car and back_car != lead_car and back_gap_raw <= MAX_RADAR_RANGE) else float('inf'),
                        'v_rear': float(back_car.velocity) if back_car else 0.0,
                        'e_f': float(e_f),
                        'target_v': float(target_v),
                        'v_err': float(v_err),
                        'delta_a': float(delta_a),
                        'jerk': float(abs(delta_a) / self.dt),
                        'act_delta': float(act_delta),
                        'has_collided': bool(has_collided),
                        'is_emergency': bool(is_emergency)
                    },
                    'rewards': {
                        # 8 Core Group Rewards
                        'R_safety': float(R_safety),
                        'R_headway': float(R_headway),
                        'R_velocity': float(R_velocity),
                        'R_string': float(R_string),
                        'R_standstill': float(R_standstill),
                        'R_bilateral': float(R_bilateral),
                        'R_comfort': float(R_comfort),
                        'R_energy': float(R_energy),
                        # Sub-component terms for granular inspection
                        'r_collision': float(r_collision),
                        'r_danger': float(r_danger),
                        'r_safety_brake': float(r_safety_brake),
                        'r_ttc': float(r_ttc),
                        'r_drac': float(r_drac),
                        'r_headway': float(r_headway),
                        'r_hw_catchup': float(r_hw_catchup),
                        'r_cut_in_x': float(r_cut_in_x),
                        'r_lag': float(r_lag),
                        'r_catchup': float(r_catchup),
                        'w_energy': float(w_energy),
                        'h': float(h),
                        'ttc': float(ttc),
                        'r_open_road_hesitation': float(r_open_road_hesitation),
                        'r_v_match': float(r_v_match),
                        'r_approach_decel': float(r_approach_decel),
                        'r_closing_damp': float(r_closing_damp),
                        'r_speed': float(r_speed),
                        'r_speed_linear': float(r_speed_linear),
                        'r_stall': float(r_stall),
                        'r_string': float(r_string),
                        'r_panic_brake': float(r_panic_brake),
                        'r_standstill_gap': float(r_standstill_gap),
                        'r_premature_stop': float(r_premature_stop),
                        'r_standstill_hold': float(r_standstill_hold),
                        'r_launch': float(r_launch),
                        'r_bcc_tailgate': float(r_bcc_tailgate),
                        'r_bcc_damp': float(r_bcc_damp),
                        'r_bcc_consensus': float(r_bcc_consensus),
                        'r_bcc': float(r_bcc),
                        'r_accel': float(r_accel),
                        'r_jerk': float(r_jerk),
                        'r_act_delta': float(r_act_delta),
                        'r_flip': float(r_flip),
                        'r_comf': float(r_jerk + r_act_delta + r_flip),
                        'r_cruise_lock': float(r_cruise_lock),
                        'r_energy': float(r_energy),
                        'r_eco_accel': float(r_eco_accel),
                        'r_coast': float(r_coast),
                    },
                    'total_reward': float(rewards[obs_idx])
                })
            
        if return_breakdown:
            return rewards, breakdowns
        return rewards

    def _check_collision(self):
        return getattr(self.city, 'collided_this_step', False) or any(
            getattr(c, 'just_collided', False) or getattr(c, 'collision_timer', 0) == 40
            for c in self.city.cars
        )

    # Required VecEnv methods
    def close(self): pass
    def get_attr(self, attr_name, indices=None): return [None]*self.num_rl_cars
    def set_attr(self, attr_name, value, indices=None): pass
    def env_method(self, method_name, *method_args, indices=None, **method_kwargs): return [None]*self.num_rl_cars
    def env_is_wrapped(self, wrapper_class, indices=None): return [False]*self.num_rl_cars
    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()
