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
    def update_causal_front_deriv(car, front_car, front_vel, front_rel_vel, step_key, dt):
        """
        Causal finite-difference estimator of front-car acceleration and closing-rate derivative
        from cached perceived states (zero oracle peeking; updated at most once per step).
        """
        state = getattr(car, '_vel_deriv_state', None)
        front_id = id(front_car) if front_car is not None else None
        if state is not None and state[0] == step_key and state[1] == front_id:
            return state[4], state[5]

        dt_safe = max(1e-3, float(dt))
        if state is None or state[1] != front_id or front_car is None:
            est_af = 0.0
            est_dv_dot = 0.0
        else:
            prev_fv, prev_rv = state[2], state[3]
            raw_af = max(-6.0, min(4.0, (front_vel - prev_fv) / dt_safe))
            raw_dv_dot = max(-8.0, min(8.0, (front_rel_vel - prev_rv) / dt_safe))
            est_af = 0.45 * raw_af + 0.55 * state[4]
            est_dv_dot = 0.45 * raw_dv_dot + 0.55 * state[5]

        car._vel_deriv_state = (step_key, front_id, float(front_vel), float(front_rel_vel), float(est_af), float(est_dv_dot))
        return est_af, est_dv_dot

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

        for idx, car in enumerate(self.cars):
            if getattr(car, 'is_rl', False) and not getattr(car, 'is_human', False) and hasattr(car, 'rl_action'):
                # 1. Update FSM Supervisor state
                cars_same_road = [c for c in self.cars if c.current_road == car.current_road and c != car and not getattr(c, 'has_exited', False)]
                def gap_to(other):
                    gap = (car.pos - other.pos) % road_length
                    return gap if gap > 0 else float('inf')
                front_car = min(cars_same_road, key=gap_to, default=None) if cars_same_road else None

                if front_car:
                    front_idx = self.cars.index(front_car)
                    front_pos, front_vel = car_states[front_idx]
                    ego_pos, ego_vel = car_states[idx]
                    front_gap = self.ring_gap(ego_pos, front_pos, front_car.length, road_length)
                else:
                    front_gap = float('inf')
                    ego_vel = car.velocity
                    front_vel = self.v_des

                front_rel_vel = (front_vel - ego_vel) if front_car else 0.0
                a_front_est, _ = self.update_causal_front_deriv(car, front_car, front_vel, front_rel_vel, step_key, dt)

                if not hasattr(car, 'supervisor') or car.supervisor is None:
                    car.supervisor = VehicleSupervisor()

                fsm_state = car.supervisor.update(front_car, front_gap, dt)
                car.fsm_state = fsm_state.value

                # Predictive AEB envelope from causal perceived estimates (no ground-truth peek)
                aeb_gap = front_gap if front_car else road_length
                closing_speed = (ego_vel - front_vel) if front_car else 0.0
                a_f_neg = min(0.0, a_front_est)
                v_close_pred = closing_speed + (-a_f_neg) * 0.25
                gap_pred = max(0.5, aeb_gap - max(0.0, closing_speed) * 0.20)
                ttc_pred = gap_pred / max(v_close_pred, 1e-3) if v_close_pred > 0.05 else float('inf')
                ttc_raw = aeb_gap / max(closing_speed, 1e-3) if closing_speed > 0.05 else float('inf')
                ttc = min(ttc_raw, ttc_pred)
                is_emergency = bool(front_car and (ttc < 3.4 or aeb_gap < 5.0 or (a_front_est < -1.85 and aeb_gap < 28.0)))

                # 2. Select controller based on FSM state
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
                        if (front_car and aeb_gap < 28.0)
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
                    car._rl_filtered_cmd = target_acc

                # Enforce physical constraints: jerk (rate of change of acceleration)
                last_acc = getattr(car, '_prev_acc', car.acceleration)
                max_jerk = 25.0 if (is_emergency and target_acc < last_acc) else 3.0
                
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
        self.collided_this_step = False
        for car in self.cars:
            car.just_collided = False
            car.just_collided_front = False
            car.just_collided_rear = False
            car._prev_acc = 0.0
            car._rl_filtered_cmd = 0.0
            car._vel_deriv_state = None
            if not hasattr(car, 'supervisor') or car.supervisor is None:
                car.supervisor = VehicleSupervisor()
            car.fsm_state = FSMState.FREE_CRUISE.value

    def handle_collisions(self):
        super().handle_collisions()

