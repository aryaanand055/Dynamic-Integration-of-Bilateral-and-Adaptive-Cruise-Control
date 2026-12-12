import math
import numpy as np
from simulation.city import City
from simulation.supervisor import VehicleSupervisor, FSMState

class RLCity(City):
    """
    Extended City class supporting modular FSM supervisory control:
    - CAR_FOLLOWING: 6D/9D RL model regulates gap, closing dynamics, and bilateral awareness.
    - FREE_CRUISE: Dedicated cruise controller regulates vehicle to v_des on clear roads.
    """
    @staticmethod
    def update_causal_front_deriv(car, front_car, front_vel, front_rel_vel, step_key, dt, filtered_af=None, front_gap=None, use_alpha_beta=False):
        """
        Causal estimator of front-car acceleration and closing-rate derivative from cached
        perceived states (zero oracle peeking; updated at most once per step).
        Uses alpha-beta tracking when use_alpha_beta=True (Tier 3 9D) and EWMA finite difference otherwise (6D).
        """
        state = getattr(car, '_vel_deriv_state', None)
        front_id = id(front_car) if front_car is not None else None
        if state is not None and state[0] == step_key and state[1] == front_id:
            return state[4], state[5]

        dt_safe = max(1e-3, float(dt))
        if use_alpha_beta:
            prev_gap = state[6] if (state is not None and len(state) > 6) else None
            is_cut_jump = (
                front_gap is not None
                and prev_gap is not None
                and abs(float(front_gap) - float(prev_gap)) > 6.0
            )
            if state is None or state[1] != front_id or front_car is None or is_cut_jump:
                v_f_hat = float(front_vel)
                dv_hat = float(front_rel_vel)
                est_af = 0.0
                est_dv_dot = 0.0
            else:
                alpha = 0.48
                beta = 0.11
                vf_pred = state[2] + state[4] * dt_safe
                r_vf = float(front_vel) - vf_pred
                v_f_hat = vf_pred + alpha * r_vf
                est_af = max(-6.0, min(4.0, state[4] + (beta / dt_safe) * r_vf))

                dv_pred = state[3] + state[5] * dt_safe
                r_dv = float(front_rel_vel) - dv_pred
                dv_hat = dv_pred + alpha * r_dv
                est_dv_dot = max(-8.0, min(8.0, state[5] + (beta / dt_safe) * r_dv))

            cur_gap = float(front_gap) if (front_car is not None and front_gap is not None) else None
            car._vel_deriv_state = (
                step_key,
                front_id,
                float(v_f_hat),
                float(dv_hat),
                float(est_af),
                float(est_dv_dot),
                cur_gap,
            )
            return est_af, est_dv_dot

        if state is None or state[1] != front_id or front_car is None:
            est_af = 0.0
            est_dv_dot = 0.0
        else:
            prev_fv, prev_rv = state[2], state[3]
            raw_af = max(-6.0, min(4.0, (front_vel - prev_fv) / dt_safe))
            raw_dv_dot = max(-8.0, min(8.0, (front_rel_vel - prev_rv) / dt_safe))
            est_af = float(filtered_af) if filtered_af is not None else (0.45 * raw_af + 0.55 * state[4])
            est_dv_dot = 0.45 * raw_dv_dot + 0.55 * state[5]

        car._vel_deriv_state = (step_key, front_id, float(front_vel), float(front_rel_vel), float(est_af), float(est_dv_dot))
        return est_af, est_dv_dot

    @staticmethod
    def condition_perception(city, car, car_idx, front_car, back_car, perceived_states, road_length, step_key, dt, v_des_fallback=15.0):
        """
        Causal alpha-beta signal conditioning for noisy radar perception (sensor_noise > 0).
        Under nominal zero-noise conditions (sensor_noise <= 0), returns exact unblurred perceived states.
        Cached per (step_key, front_id, back_id) so get_city_obs and driver_decision stay consistent within a step.
        Returns: (ego_vel, front_gap, front_vel, a_front_est_or_None, back_gap, back_vel)
        """
        ego_pos_raw, ego_vel_raw = perceived_states[car_idx]
        if front_car is not None:
            front_idx = city.cars.index(front_car)
            front_pos_raw, front_vel_raw = perceived_states[front_idx]
            fg_raw = City.ring_gap(ego_pos_raw, front_pos_raw, front_car.length, road_length)
        else:
            fg_raw = float('inf')
            front_vel_raw = float(v_des_fallback)

        if back_car is not None:
            back_idx = city.cars.index(back_car)
            back_pos_raw, back_vel_raw = perceived_states[back_idx]
            bg_raw = City.ring_gap(back_pos_raw, ego_pos_raw, car.length, road_length)
        else:
            bg_raw = float('inf')
            back_vel_raw = ego_vel_raw

        sigma = float(getattr(city, 'sensor_noise', 0.0))
        if sigma <= 0.0:
            return float(ego_vel_raw), float(fg_raw), float(front_vel_raw), None, float(bg_raw), float(back_vel_raw)

        f_id = id(front_car) if front_car is not None else None
        b_id = id(back_car) if back_car is not None else None

        dt_safe = max(1e-3, float(dt))
        r_v_base = float(np.clip(0.16 + 0.34 * sigma, 0.16, 0.33))
        alpha_v = 1.0 - r_v_base * r_v_base
        beta_v = (1.0 - r_v_base) ** 2
        alpha_g_base = float(np.clip(0.94 - 0.14 * sigma, 0.87, 0.94))
        alpha_g = alpha_g_base
        beta_a_base = float(np.clip(0.32 - 0.24 * sigma, 0.20, 0.32))

        st = getattr(car, '_perc_filter_state', None)
        if st is None:
            st = {}

        if st.get('ev_step') == step_key:
            ev_est, ea_est = st['ev'], st['ea']
            ev_prev_for_gap = st.get('ev_prev', ev_est)
        elif 'ev' not in st:
            ev_est, ea_est = float(ego_vel_raw), 0.0
            ev_prev_for_gap = ev_est
        else:
            ev_prev_for_gap = st['ev']
            ev_pred = max(0.0, st['ev'] + st['ea'] * dt_safe)
            res_ev = float(ego_vel_raw) - ev_pred
            ego_maneuver = float(np.clip((-res_ev - 0.40) / 0.80, 0.0, 1.0))
            r_ev = r_v_base * (1.0 - ego_maneuver) + 0.16 * ego_maneuver
            alpha_ev = 1.0 - r_ev * r_ev
            beta_ev = (1.0 - r_ev) ** 2
            ev_est = max(0.0, ev_pred + alpha_ev * res_ev)
            ea_est = float(np.clip(st['ea'] + (beta_ev / dt_safe) * res_ev, -6.0, 4.0))

        if st.get('f_step') == step_key and st.get('f_id') == f_id:
            fg_est, fv_est, fa_est, fa_smooth = st['fg'], st['fv'], st['fa'], st.get('fa_smooth', st['fa'])
        elif (
            'f_id' not in st or st['f_id'] != f_id or front_car is None
            or not np.isfinite(fg_raw) or not np.isfinite(st.get('fg', float('nan')))
            or abs(fg_raw - st['fg']) > 8.0
        ):
            fg_est = float(fg_raw)
            fv_est = float(front_vel_raw)
            fa_est = 0.0
            fa_smooth = 0.0
        else:
            fv_pred = max(0.0, st['fv'] + st['fa'] * dt_safe)
            res_fv = float(front_vel_raw) - fv_pred
            fg_pred = st['fg'] + (st['fv'] - ev_prev_for_gap) * dt_safe
            res_fg = float(fg_raw) - fg_pred
            closing_prev = st['ev'] - st['fv'] if 'ev' in st else 0.0
            # Innovation/maneuver gate: smooth during steady cruise, snap to zero lag on closing/braking waves
            maneuver = max(
                float(np.clip((-res_fv - max(0.30, 0.9 * sigma)) / 0.75, 0.0, 1.0)),
                float(np.clip((-res_fg - max(0.45, 1.6 * sigma)) / 1.2, 0.0, 1.0)),
                float(np.clip((closing_prev - 0.60) / 1.0, 0.0, 1.0)),
            )
            r_v = r_v_base * (1.0 - maneuver) + 0.14 * maneuver
            alpha_v = 1.0 - r_v * r_v
            beta_v = (1.0 - r_v) ** 2
            alpha_g = alpha_g_base * (1.0 - maneuver) + 0.96 * maneuver
            beta_a = min(0.55, beta_a_base + 0.28 * maneuver)
            fv_est = max(0.0, fv_pred + alpha_v * res_fv)
            fa_est = float(np.clip(st['fa'] + (beta_v / dt_safe) * res_fv, -6.0, 4.0))
            fa_smooth = float(np.clip(beta_a * fa_est + (1.0 - beta_a) * st.get('fa_smooth', 0.0), -6.0, 4.0))
            fg_est = float(fg_pred + alpha_g * res_fg)

        if back_car is None:
            bg_est, bv_est, ba_est = float(bg_raw), float(ev_est), 0.0
            b_step_val = st.get('b_step')
            b_id_val = st.get('b_id')
        elif st.get('b_step') == step_key and st.get('b_id') == b_id:
            bg_est, bv_est, ba_est = st['bg'], st['bv'], st['ba']
            b_step_val, b_id_val = step_key, b_id
        elif (
            'b_id' not in st or st['b_id'] != b_id
            or not np.isfinite(bg_raw) or not np.isfinite(st.get('bg', float('nan')))
            or abs(bg_raw - st['bg']) > 8.0
        ):
            bg_est = float(bg_raw)
            bv_est = float(back_vel_raw)
            ba_est = 0.0
            b_step_val, b_id_val = step_key, b_id
        else:
            bv_pred = max(0.0, st['bv'] + st['ba'] * dt_safe)
            res_bv = float(back_vel_raw) - bv_pred
            bv_est = max(0.0, bv_pred + alpha_v * res_bv)
            ba_est = float(np.clip(st['ba'] + (beta_v / dt_safe) * res_bv, -6.0, 4.0))
            bg_pred = st['bg'] + (ev_prev_for_gap - st['bv']) * dt_safe
            bg_est = float(bg_pred + alpha_g * (float(bg_raw) - bg_pred))
            b_step_val, b_id_val = step_key, b_id

        st.update({
            'ev_step': step_key, 'ev': ev_est, 'ea': ea_est, 'ev_prev': ev_prev_for_gap,
            'f_step': step_key, 'f_id': f_id, 'fg': fg_est, 'fv': fv_est, 'fa': fa_est, 'fa_smooth': fa_smooth,
        })
        if back_car is not None:
            st.update({'b_step': b_step_val, 'b_id': b_id_val, 'bg': bg_est, 'bv': bv_est, 'ba': ba_est})
        car._perc_filter_state = st
        return (ev_est, fg_est, fv_est, fa_smooth if front_car is not None else 0.0, bg_est, bv_est)

    def driver_decision(self):
        # Save previous acceleration for RL-controlled cars to calculate jerk properly
        for car in self.cars:
            if getattr(car, 'is_rl', False):
                car._prev_acc = car.acceleration

        # Let the standard heuristic compute accelerations for all cars
        super().driver_decision()

        # Overwrite acceleration for RL-controlled cars via FSM supervisor
        dt = self.dt
        road_length = self.roads[0].length if self.roads else 1000
        car_states = self.get_perceived_car_states() if hasattr(self, 'get_perceived_car_states') else [(c.pos, c.velocity) for c in self.cars]
        step_key = (getattr(self, 'step_count', 0), len(getattr(self, '_delay_buffer', [])))
        use_tier3 = (getattr(self, '_obs_dim', 6) == 9)

        for idx, car in enumerate(self.cars):
            if getattr(car, 'is_rl', False) and not getattr(car, 'is_human', False) and hasattr(car, 'rl_action'):
                # 1. Update FSM Supervisor state
                cars_same_road = [c for c in self.cars if c.current_road == car.current_road and c != car and not getattr(c, 'has_exited', False)]
                def gap_to(other):
                    gap = (car.pos - other.pos) % road_length
                    return gap if gap > 0 else float('inf')
                front_car = min(cars_same_road, key=gap_to, default=None) if cars_same_road else None

                if front_car:
                    if use_tier3:
                        ego_pos, ego_vel = car_states[idx]
                        front_idx = self.cars.index(front_car)
                        front_pos, front_vel = car_states[front_idx]
                        front_gap = City.ring_gap(ego_pos, front_pos, front_car.length, road_length)
                        filtered_af = None
                    else:
                        ego_vel, front_gap, front_vel, filtered_af, _, _ = self.condition_perception(
                            self, car, idx, front_car, None, car_states, road_length, step_key, dt, v_des_fallback=self.v_des
                        )
                else:
                    front_gap = float('inf')
                    ego_vel = car_states[idx][1] if use_tier3 else car.velocity
                    front_vel = self.v_des
                    filtered_af = None

                front_rel_vel = (front_vel - ego_vel) if front_car else 0.0
                a_front_est, _ = self.update_causal_front_deriv(
                    car, front_car, front_vel, front_rel_vel, step_key, dt,
                    filtered_af=filtered_af,
                    front_gap=(front_gap if (use_tier3 and front_car) else None),
                    use_alpha_beta=use_tier3,
                )

                if not hasattr(car, 'supervisor') or car.supervisor is None:
                    car.supervisor = VehicleSupervisor()

                fsm_state = car.supervisor.update(front_car, front_gap, dt)
                car.fsm_state = fsm_state.value

                # Predictive AEB envelope from causal perceived estimates (no ground-truth peek)
                delay_est = float(getattr(self, 'sensor_delay', 0.0))
                noise_sigma = float(getattr(self, 'sensor_noise', 0.0))
                has_degradation = (not use_tier3) and (delay_est > 0.0 or noise_sigma > 0.0)

                aeb_gap = front_gap if front_car else road_length
                closing_speed = (ego_vel - front_vel) if front_car else 0.0
                a_f_neg = min(0.0, a_front_est)

                if has_degradation:
                    gap_uncert = 1.8 * noise_sigma
                    vel_uncert = (0.45 * noise_sigma) if (closing_speed > 0.25 or a_f_neg < -0.9) else 0.0
                    aeb_gap_eff = aeb_gap - gap_uncert
                    v_close_eff = closing_speed + vel_uncert
                    tau_v = 0.25 + 1.05 * delay_est
                    tau_g = 0.20 + 1.25 * delay_est
                else:
                    aeb_gap_eff = aeb_gap
                    v_close_eff = closing_speed
                    tau_v = 0.25
                    tau_g = 0.20

                v_close_pred = v_close_eff + (-a_f_neg) * tau_v
                gap_pred = max(0.5, aeb_gap_eff - max(0.0, v_close_eff) * tau_g)
                ttc_pred = gap_pred / max(v_close_pred, 1e-3) if v_close_pred > 0.05 else float('inf')
                ttc_raw = max(0.2, aeb_gap_eff) / max(v_close_eff, 1e-3) if v_close_eff > 0.05 else float('inf')
                ttc = min(ttc_raw, ttc_pred)
                aeb_gap_delay_bound = (
                    aeb_gap_eff - max(0.0, v_close_eff) * delay_est - 0.5 * (-a_f_neg) * (delay_est ** 2)
                ) if has_degradation else aeb_gap_eff
                emg_range = 40.0 if has_degradation else 28.0
                is_emergency = bool(front_car and (ttc < 3.4 or aeb_gap_delay_bound < 5.0 or (a_front_est < -1.85 and aeb_gap_delay_bound < emg_range)))

                # 2. Select controller based on FSM state
                aeb_active = False
                if fsm_state == FSMState.FREE_CRUISE:
                    target_acc = car.supervisor.compute_free_cruise_acceleration(
                        car=car,
                        v_des=self.v_des,
                        dt=dt,
                        min_a=self.min_a,
                        max_a=self.max_a,
                        kc=self.kc,
                        max_jerk=5.0
                    )
                else:
                    # CAR_FOLLOWING: Direct acceleration command from the RL model
                    raw_acc = float(car.rl_action)
                    raw_acc = max(self.min_a, min(self.max_a, raw_acc))

                    # Continuous soft-shrinkage deadzone avoids step discontinuity around 0
                    if abs(raw_acc) <= 0.03:
                        raw_acc = 0.0
                    else:
                        raw_acc = float(np.sign(raw_acc) * (abs(raw_acc) - 0.03))

                    # Smooth regime-adaptive actuator dynamics filter (tau~0.26s calm -> bypass in emergency)
                    last_acc = getattr(car, '_prev_acc', car.acceleration)
                    w_lead_emg = (
                        float(np.clip((-a_front_est - 1.75) / 1.25, 0.0, 1.0))
                        if (front_car and aeb_gap < emg_range)
                        else 0.0
                    )
                    w_emg = max(
                        float(np.clip((4.0 - ttc) / 1.2, 0.0, 1.0)),
                        float(np.clip((-1.5 - raw_acc) / 1.0, 0.0, 1.0)) if raw_acc < last_acc else 0.0,
                        w_lead_emg,
                    )
                    alpha = 0.28 + 0.72 * w_emg
                    prev_cmd = getattr(car, '_rl_filtered_cmd', raw_acc)
                    target_acc = alpha * raw_acc + (1.0 - alpha) * prev_cmd

                    # Noise/delay-aware predictive AEB braking floor (inactive under 0ms / 0cm nominal)
                    if has_degradation and front_car is not None:
                        kin_threat = False
                        a_req_kin = 0.0
                        if a_f_neg < -1.1 and (closing_speed > 0.25 or ttc < 4.5) and aeb_gap_delay_bound < 46.0:
                            d_f_stop = (max(0.0, front_vel) ** 2) / (2.0 * max(1.0, -a_f_neg))
                            d_avail = aeb_gap_eff - max(0.0, ego_vel) * (delay_est + 0.15) + d_f_stop - 4.2
                            if d_avail <= 0.5:
                                kin_threat = True
                                a_req_kin = self.min_a
                            else:
                                a_req_cand = - (max(0.0, ego_vel) ** 2) / (2.0 * d_avail)
                                if a_req_cand < -1.8:
                                    kin_threat = True
                                    a_req_kin = a_req_cand

                        if (
                            kin_threat
                            or (ttc < 3.4 and closing_speed > 0.40 and (aeb_gap_delay_bound < 26.0 or (closing_speed > 2.5 and aeb_gap_delay_bound < 42.0)))
                            or (aeb_gap_delay_bound < 7.0 and closing_speed > 0.15)
                            or (aeb_gap_delay_bound < 4.5 and closing_speed > -0.25)
                        ):
                            stop_buf = max(0.35, aeb_gap_delay_bound - 4.4)
                            a_req_aeb = - (max(0.0, v_close_eff) ** 2) / (2.0 * stop_buf) + 1.10 * a_f_neg
                            if kin_threat:
                                a_req_aeb = min(a_req_aeb, a_req_kin)
                            if aeb_gap_delay_bound < 4.5 and closing_speed > 0.15:
                                a_req_aeb = min(a_req_aeb, -4.0)
                            a_req_aeb = max(self.min_a, min(0.0, a_req_aeb))
                            if target_acc > a_req_aeb:
                                target_acc = a_req_aeb
                                aeb_active = True

                    car._rl_filtered_cmd = target_acc

                # Enforce physical constraints: jerk (rate of change of acceleration)
                last_acc = getattr(car, '_prev_acc', car.acceleration)
                max_jerk = 25.0 if ((is_emergency or aeb_active) and target_acc < last_acc) else 3.0
                
                # Low-speed deceleration tapering for silky-smooth stop transition (eliminates late-stop jerk spike)
                if not is_emergency and car.velocity < 0.60 and target_acc < 0.0:
                    target_acc = max(target_acc, -max(0.12, car.velocity * 1.5))
                
                jerk = (target_acc - last_acc) / dt
                if jerk > max_jerk:
                    acc = last_acc + max_jerk * dt
                elif jerk < -max_jerk:
                    acc = last_acc - max_jerk * dt
                else:
                    acc = target_acc
                
                # If car is at rest, physical holding brake gives zero net acceleration
                # Tapering ensures acc is already near zero (|acc| < 0.15), eliminating any step jerk discontinuity
                if (car.velocity <= 1e-4 and acc <= 0.0) or (car.velocity <= 0.02 and front_car and front_car.velocity <= 0.02):
                    acc = 0.0
                    car.velocity = 0.0
                    car._rl_filtered_cmd = 0.0

                car.acceleration = acc

    def init(self, *args, **kwargs):
        super().init(*args, **kwargs)
        self._obs_dim = 6
        self.collided_this_step = False
        for car in self.cars:
            car.just_collided = False
            car.just_collided_front = False
            car.just_collided_rear = False
            car._prev_acc = 0.0
            car._rl_filtered_cmd = 0.0
            car._vel_deriv_state = None
            car._perc_filter_state = None
            car._perc_cache = None
            if not hasattr(car, 'supervisor') or car.supervisor is None:
                car.supervisor = VehicleSupervisor()
            car.fsm_state = FSMState.FREE_CRUISE.value

    def handle_collisions(self):
        super().handle_collisions()

