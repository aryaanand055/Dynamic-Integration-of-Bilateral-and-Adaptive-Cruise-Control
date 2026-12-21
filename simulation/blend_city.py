"""
blend_city.py: one city class for every ACC/BCC-family follower controller.

Every automated follower uses the SAE dynamic-integration law

    a = kd (s_f - s_des) + kv (v_l - v) + iF [ kd (s_des - s_r) + kv (v_r - v) ]

and the controllers differ only in where iF comes from:

    'ACC'      iF = 0 (City's ACC law, including its free-cruise rule)
    'BCC'      iF = 1
    'SAE'      iF from City.calculate_integration_factor (the hand-designed rule of the SAE paper)
    'LEARNED'  iF = (rl_action + 1) / 2, set per car by a policy (rl_action in [-1, 1])
    'FIXED'    iF = fixed_if for every car
    'RESIDUAL' iF = clip(iF_SAE + RESIDUAL_SCALE * rl_action, 0, 1): a learned correction on top of
               the SAE rule (the SAE rule's own smoothed state is kept separately in car._sae_if)
    'MPC'      not a blend: linear ACC-MPC on the front car only (simulation/mpc_follower.py),
               baseline; its command goes through the same actuator model
    'MPC_IF'   bilateral MPC: the BCC term in the MPC cost is weighted by iF = (rl_action + 1) / 2
               (fixed_if is used instead when no policy sets rl_action: see mpc_fixed)
    'ACCEL'    pure learned acceleration: u = rl_action mapped to [min_a, max_a] (0 -> 0 m/s^2);
               no MPC, no supervisor, same actuator model
    'MPC_RES'  front-only MPC plus a learned correction RES_ACC_SCALE * rl_action (m/s^2) applied
               through the MPC's constrained QP (predictive safety filter)

Lead car, human (IDM) cars, scripted cars and the trailing car are handled exactly as in City.
All controllers share City's actuator model (0.40/0.60 command filter, 5 m/s^3 jerk limit,
25 m/s^3 when braking hard, standstill hold). There is no extra supervisory layer.

Rear-sensor degradation (rear_noise, rear_dropout) corrupts only the rear measurement
(gap to and speed of the car behind). It therefore affects BCC, SAE, LEARNED and FIXED and
leaves ACC untouched, which is the real-world asymmetry: ACC needs no rear sensor.
"""
import math
import numpy as np

from simulation.city import City

RESIDUAL_SCALE = 0.5
CONTROLLERS = ('ACC', 'BCC', 'SAE', 'LEARNED', 'FIXED', 'RESIDUAL', 'MPC', 'MPC_IF', 'MPC_RES', 'MPC_FIXED', 'ACCEL')
RES_ACC_SCALE = 1.5


class BlendCity(City):
    def __init__(self, controller='SAE', fixed_if=0.5):
        super().__init__()
        assert controller in CONTROLLERS, controller
        self.controller = controller
        self.fixed_if = float(fixed_if)
        self.rear_noise = 0.0        # std of rear-gap noise (m); speed noise is half of it (m/s)
        self.rear_dropout = 0.0      # probability per step that the rear reading is lost
        self._rear_rng = np.random.default_rng(0)

    def init(self, *args, rear_noise=0.0, rear_dropout=0.0, rear_seed=0, **kwargs):
        kwargs['model'] = 'ACC' if self.controller == 'ACC' else 'ACC+BCC'
        super().init(*args, **kwargs)
        self.rear_noise = float(rear_noise)
        self.rear_dropout = float(rear_dropout)
        self._rear_rng = np.random.default_rng(rear_seed)
        for car in self.cars:
            car.rl_action = 0.0
            car.is_rl = False
            car.integration_factor = 0.0 if self.controller == 'ACC' else 1.0
            car._rear_hold = None
            car._sae_if = 1.0   # same start as the SAE controller
        if self.controller.startswith('MPC'):
            from simulation.mpc_follower import MPCFollower
            self._mpc = MPCFollower(self.dt, self.min_dis, self.reaction_time, self.min_a, self.max_a,
                                    self.min_gap, **getattr(self, 'mpc_params', {}))
            for car in self.cars:
                car.integration_factor = 0.0

    # ------------------------------------------------------------------ #
    def _controlled(self, idx, car):
        """True if this car is driven by the blended law (else City handles it)."""
        if idx == 0 or getattr(car, 'has_exited', False):
            return False
        if getattr(car, 'is_human', False) and getattr(car, 'human_profile', None):
            return False
        if getattr(car, 'is_reckless', False):
            return False
        if idx in getattr(self, 'car_velocity_profiles', {}) and self.car_velocity_profiles[idx]:
            return False
        if idx == len(self.cars) - 1 and getattr(self, 'follower_velocity_profile', None):
            return False
        return True

    def neighbours(self, car):
        L = self.roads[0].length if self.roads else 1000
        others = [c for c in self.cars if c is not car and not getattr(c, 'has_exited', False)]
        if not others:
            return None, None
        front = min(others, key=lambda o: ((car.pos - o.pos) % L) or float('inf'))
        back = min(others, key=lambda o: ((o.pos - car.pos) % L) or float('inf'))
        return front, back

    def rear_measurement(self, car, back_car, car_states):
        """Rear gap and rear speed as the ego's rear sensor reports them (with degradation)."""
        L = self.roads[0].length if self.roads else 1000
        idx = self.cars.index(car)
        bidx = self.cars.index(back_car)
        car_pos, car_vel = car_states[idx]
        bpos, bvel = car_states[bidx]
        gap = self.ring_gap(bpos, car_pos, car.length, L)
        if self.rear_dropout > 0 and self._rear_rng.random() < self.rear_dropout and car._rear_hold is not None:
            return car._rear_hold   # sensor returns its last reading (frozen) during a dropout
        if self.rear_noise > 0:
            gap += float(self._rear_rng.normal(0.0, self.rear_noise))
            bvel = max(0.0, bvel + float(self._rear_rng.normal(0.0, 0.5 * self.rear_noise)))
        car._rear_hold = (gap, bvel)
        return gap, bvel

    def driver_decision(self):
        # Let City move the lead, humans, scripted cars and the trailing car; remember the
        # pre-step actuator state of the cars we re-drive so the actuator model is applied once.
        saved = {i: (c.acceleration, getattr(c, '_filtered_cmd', c.acceleration), c.integration_factor)
                 for i, c in enumerate(self.cars) if self._controlled(i, c)}
        pre_acc = [c.acceleration for c in self.cars]
        super().driver_decision()
        if self.controller == 'ACC':
            return   # City's ACC branch is already exactly the ACC controller
        # City evaluates cars front to back, so when it computes car i the rear car still holds
        # its previous-step acceleration (the SAE rule reads it). Reproduce that ordering.
        post_acc = [c.acceleration for c in self.cars]
        for c, a in zip(self.cars, pre_acc):
            c.acceleration = a
        new_acc = {}
        L = self.roads[0].length if self.roads else 1000
        car_states = self.get_perceived_car_states()
        for idx, (last_acc, prev_cmd, prev_if) in saved.items():
            car = self.cars[idx]
            car.integration_factor = prev_if   # undo City's own update of the smoothed iF
            front, back = self.neighbours(car)
            car_pos, car_vel = car_states[idx]
            fidx = self.cars.index(front)
            fpos, fvel = car_states[fidx]
            front_gap = self.ring_gap(car_pos, fpos, front.length, L)
            desired_gap = self.min_dis + car_vel * self.reaction_time

            if idx == len(self.cars) - 1 or back is None:
                # Trailing car: no rear neighbour, City's ACC rule (same as City's ACC+BCC/BCC)
                if front_gap >= 70.0:
                    acc = self.kc * (self.v_des - car_vel)
                else:
                    acc = self.kd * (front_gap - desired_gap) + self.kv * (fvel - car_vel)
                car.integration_factor = 0.0
            elif self.controller == 'MPC':
                acc = self._mpc.command(front_gap, car_vel, fvel, last_acc, prev_cmd)
            elif self.controller in ('MPC_IF', 'MPC_FIXED'):
                back_gap, vb = self.rear_measurement(car, back, car_states)
                if self.controller == 'MPC_FIXED':
                    iF = self.fixed_if
                else:
                    iF = float(np.clip((getattr(car, 'rl_action', 0.0) + 1.0) / 2.0, 0.0, 1.0))
                car.integration_factor = iF
                acc = self._mpc.command(front_gap, car_vel, fvel, last_acc, prev_cmd,
                                        rear_gap=back_gap, v_rear=vb, iF=iF)
            elif self.controller == 'ACCEL':
                u = float(np.clip(getattr(car, 'rl_action', 0.0), -1.0, 1.0))
                acc = u * self.max_a if u > 0 else -u * self.min_a
            elif self.controller == 'MPC_RES':
                back_gap, vb = self.rear_measurement(car, back, car_states)   # keeps sensor state identical
                acc = self._mpc.command(front_gap, car_vel, fvel, last_acc, prev_cmd,
                                        rear_gap=back_gap, v_rear=vb, iF=0.0,
                                        delta=RES_ACC_SCALE * float(getattr(car, 'rl_action', 0.0)))
                car._mpc_nominal = self._mpc.last_nominal
            else:
                back_gap, vb = self.rear_measurement(car, back, car_states)
                if self.controller == 'BCC':
                    iF = 1.0
                elif self.controller == 'FIXED':
                    iF = self.fixed_if
                elif self.controller == 'LEARNED':
                    iF = float(np.clip((getattr(car, 'rl_action', 0.0) + 1.0) / 2.0, 0.0, 1.0))
                else:  # SAE rule: City's own integration factor with its X envelope
                    ae = abs(self.min_a)
                    af = ae * 0.7
                    Tr = self.reaction_time
                    Gf = car_vel * Tr + ((fvel - car_vel) ** 2) / (2 * ae) + self.min_gap
                    Gr = vb * Tr + ((vb - car_vel) ** 2) / (2 * af) + self.min_gap
                    X = Gf + car.length + Gr
                    if self.controller == 'RESIDUAL':
                        car.integration_factor = car._sae_if      # SAE rule smooths its own state
                        car._sae_if = self.calculate_integration_factor(front_gap, back_gap, X, car, front, back, idx)
                        iF = float(np.clip(car._sae_if + RESIDUAL_SCALE * getattr(car, 'rl_action', 0.0), 0.0, 1.0))
                    else:
                        iF = self.calculate_integration_factor(front_gap, back_gap, X, car, front, back, idx)
                car.integration_factor = iF
                acc = (self.kd * (front_gap - desired_gap) + self.kv * (fvel - car_vel)
                       + iF * (self.kd * (desired_gap - back_gap) + self.kv * (vb - car_vel)))
            acc = max(self.min_a, min(self.max_a, acc))
            new_acc[idx] = self._actuate(acc, last_acc, prev_cmd, car)
        for i, c in enumerate(self.cars):
            c.acceleration = new_acc.get(i, post_acc[i])

    def _actuate(self, acc, last_acc, prev_cmd, car):
        """City's actuator model, verbatim."""
        dt = self.dt
        if acc < -2.5 and acc < last_acc:
            target = acc
        else:
            target = 0.40 * acc + 0.60 * prev_cmd
        car._filtered_cmd = target
        jerk = (target - last_acc) / dt
        max_jerk = 25.0 if (target < -1.5 and target < last_acc) else 5.0
        if jerk > max_jerk:
            out = last_acc + max_jerk * dt
        elif jerk < -max_jerk:
            out = last_acc - max_jerk * dt
        else:
            out = target
        if car.velocity <= 1e-4 and out <= 0.0:
            out = 0.0
        return out
