"""Road-aware ACC v2; SI units throughout. No safety shield."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Config:
    dt: float = 0.1
    steps: int = 1000
    standstill_gap: float = 5.0
    time_headway: float = 1.5
    fixed_gap: float | None = None
    max_speed: float = 40.0
    max_accel: float = 4.0
    actuator_tau: float = 0.3
    min_gap: float = 4.0
    max_gap: float = 150.0
    road: str = 'flat'
    mass: float = 1500.0
    gravity: float = 9.81
    air_density: float = 1.225
    drag_area: float = 0.65
    rolling_coefficient: float = 0.012
    friction: float = 0.9
    grade: float = 0.05  # rise/run, not degrees
    reward_variant: str = 'full'

    def __post_init__(self):
        if self.road not in (*ROADS, 'randomized'):
            raise ValueError('Unknown road')
        if self.reward_variant not in ('full', 'no_ttc', 'no_comfort', 'symmetric'):
            raise ValueError('Unknown reward variant')
        values = (self.dt, self.max_speed, self.max_accel, self.mass,
                  self.gravity, self.air_density, self.drag_area, self.friction)
        if any(not np.isfinite(x) or x <= 0 for x in values):
            raise ValueError('Physical scales must be finite and positive')
        if self.steps < 1 or int(self.steps) != self.steps:
            raise ValueError('steps must be a positive integer')
        if not (0 <= self.min_gap < self.max_gap) or self.actuator_tau < 0:
            raise ValueError('Invalid gap bounds or actuator lag')
        if not np.isfinite(self.grade) or self.rolling_coefficient < 0:
            raise ValueError('Invalid road parameters')
        if self.fixed_gap is not None and not self.min_gap < self.fixed_gap < self.max_gap:
            raise ValueError('Fixed target must lie within gap bounds')


ROADS = ('flat', 'uphill', 'downhill', 'variable', 'wet', 'gravel', 'combined')
ENVIRONMENT_VERSION = 'acc-road-v2'


def road_parameters(road, t, c):
    grade = c.grade if road == 'uphill' else -c.grade if road == 'downhill' else 0.0
    if road in ('variable', 'combined'):
        grade = c.grade * np.sin(2*np.pi*t/60)
    mu = min(c.friction, 0.3) if road in ('wet', 'combined') else min(c.friction, 0.5) if road == 'gravel' else c.friction
    rolling = 0.03 if road == 'gravel' else c.rolling_coefficient
    return float(grade), float(mu), float(rolling)


def target_gap(speed, c):
    return c.fixed_gap if c.fixed_gap is not None else c.standstill_gap + c.time_headway * speed


def reward_terms(gap, ego, lead, jerk, accel, c):
    error = gap - target_gap(ego, c)
    # Same peak on both sides: continuous, with tighter tolerance when too close.
    sigma = 6.0 if c.reward_variant == "symmetric" else (3.0 if error < 0 else 6.0)
    closing = ego - lead
    ttc = gap / closing if closing > 1e-6 else float('inf')
    return dict(tracking=float(np.exp(-0.5 * (error / sigma)**2)),
                speed=float(0.4 / (1 + ((lead-ego)/2)**2)),
                safety=float(-min(10.0, 2*np.log(4/max(ttc, 1e-6)))) if ttc < 4 and c.reward_variant != "no_ttc" else 0.0,
                comfort=float(-0.02*(jerk/2)**2) if c.reward_variant != "no_comfort" else 0.0,
                effort=float(-0.01*(accel/c.max_accel)**2)), ttc


class Simulation:
    def __init__(self, config=None):
        self.c = config or Config()

    def reset(self, seed=0, scenario='random', road=None):
        if scenario not in ('random', 'constant', 'brake', 'stop_go'):
            raise ValueError('Unknown scenario')
        self.rng = np.random.default_rng(seed)
        self.scenario = scenario
        selected_road = road or self.c.road
        if selected_road not in (*ROADS, "randomized"):
            raise ValueError("Unknown road")
        self.road = str(self.rng.choice(ROADS)) if selected_road == "randomized" else selected_road
        self.ego = float(self.rng.uniform(10,25))
        self.lead = float(np.clip(self.ego+self.rng.uniform(-2,2),0,40))
        self.gap = target_gap(self.ego,self.c)+float(self.rng.uniform(-2,5))
        self.accel = self.previous_u = self.actuator = 0.0
        self.n = 0
        # Exogenous schedule: does not depend on ego actions or episode survival.
        self.schedule = np.repeat(self.rng.uniform(-2,2, (self.c.steps+19)//20),20)
        self.done = False
        return self.observation()

    def observation(self):
        c=self.c
        return np.array([self.ego/c.max_speed, (self.lead-self.ego)/c.max_speed,
                         np.clip((self.gap-target_gap(self.ego,c))/100,-1,1),
                         np.clip(self.accel/c.max_accel,-1,1),self.previous_u], dtype=np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset after episode end')
        u=float(np.asarray(action).reshape(-1)[0])
        if not np.isfinite(u):
            raise ValueError('Action must be finite')
        u=float(np.clip(u,-1,1)); c=self.c; t=self.n*c.dt
        a_lead = {'constant':0.0, 'brake':(-4.0 if 20<=t<23 else 0.0),
                  'stop_go':(-2.0 if 10<=t<22 else (1.5 if 35<=t<50 else 0.0)),
                  'random':float(self.schedule[self.n])}[self.scenario]
        old_ego,old_lead,old_a=self.ego,self.lead,self.accel
        grade, mu, rolling = road_parameters(self.road, t, c)
        theta = np.arctan(grade)
        self.actuator += c.dt/(c.actuator_tau+c.dt)*(c.max_accel*u-self.actuator)
        traction_limit = mu*c.gravity*np.cos(theta)
        traction = float(np.clip(self.actuator, -traction_limit, traction_limit))
        drag = 0.5*c.air_density*c.drag_area*old_ego**2/c.mass
        slope = c.gravity*np.sin(theta)
        # Static rolling resistance opposes incipient forward motion at rest.
        rolling_limit = rolling*c.gravity*np.cos(theta)
        resistance = rolling_limit if old_ego > 0 else min(rolling_limit, max(0.0, traction-slope))
        applied = traction-slope-drag-resistance
        self.ego=float(np.clip(old_ego+applied*c.dt,0,c.max_speed))
        self.lead=float(np.clip(old_lead+a_lead*c.dt,0,c.max_speed))
        # Trapezoidal integration; effective acceleration respects speed bounds.
        self.accel=(self.ego-old_ego)/c.dt
        jerk=(self.accel-old_a)/c.dt
        self.gap+=0.5*((old_lead-old_ego)+(self.lead-self.ego))*c.dt
        self.previous_u=u; self.n+=1
        terms,ttc=reward_terms(self.gap,self.ego,self.lead,jerk,self.accel,c)
        collision=self.gap<=0
        violation=self.gap<c.min_gap
        lost=self.gap>c.max_gap
        terminated=violation or lost
        truncated=self.n>=c.steps and not terminated
        reward=sum(terms.values()) + (-200 if violation else -50 if lost else 0)
        self.done=terminated or truncated
        info=dict(road=self.road,grade=grade,friction=mu,rolling_coefficient=rolling,
                  command=u,actuator_request=self.actuator,traction_acceleration=traction,
                  saturation=bool(abs(self.actuator)>=traction_limit or abs(u)>=1-1e-6),
                  collision=collision,termination_cause=('collision' if collision else 'safety_gap' if violation else 'lost' if lost else 'timeout' if truncated else 'running'),
                  time=self.n*c.dt,gap=self.gap,target=target_gap(self.ego,c),
                  ego=self.ego,lead=self.lead,acceleration=self.accel,jerk=jerk,
                  ttc=ttc,violation=violation,lost=lost,success=truncated,**terms)
        return self.observation(),float(reward),terminated,truncated,info


def baseline(sim):
    """Simple PD following controller, with actuator saturation."""
    error=sim.gap-target_gap(sim.ego,sim.c)
    return np.array([np.clip((0.3*error+0.9*(sim.lead-sim.ego))/sim.c.max_accel,-1,1)],dtype=np.float32)
