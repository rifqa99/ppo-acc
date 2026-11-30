"""Simple flat-road ACC; SI units throughout. No safety shield."""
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


def target_gap(speed, c):
    return c.fixed_gap if c.fixed_gap is not None else c.standstill_gap + c.time_headway * speed


def reward_terms(gap, ego, lead, jerk, accel, c):
    error = gap - target_gap(ego, c)
    # Same peak on both sides: continuous, with tighter tolerance when too close.
    sigma = 3.0 if error < 0 else 6.0
    closing = ego - lead
    ttc = gap / closing if closing > 1e-6 else float('inf')
    return dict(tracking=float(np.exp(-0.5 * (error / sigma)**2)),
                speed=float(0.4 / (1 + ((lead-ego)/2)**2)),
                safety=float(-min(10.0, 2*np.log(4/max(ttc, 1e-6)))) if ttc < 4 else 0.0,
                comfort=float(-0.02*(jerk/2)**2),
                effort=float(-0.01*(accel/c.max_accel)**2)), ttc


class Simulation:
    def __init__(self, config=None):
        self.c = config or Config()

    def reset(self, seed=0, scenario='random'):
        if scenario not in ('random', 'constant', 'brake', 'stop_go'):
            raise ValueError('Unknown scenario')
        self.rng = np.random.default_rng(seed)
        self.scenario = scenario
        self.ego = float(self.rng.uniform(10,25))
        self.lead = float(np.clip(self.ego+self.rng.uniform(-2,2),0,40))
        self.gap = target_gap(self.ego,self.c)+float(self.rng.uniform(-2,5))
        self.accel = self.previous_u = 0.0
        self.n = 0
        # Exogenous schedule: does not depend on ego actions or episode survival.
        self.schedule = np.repeat(self.rng.uniform(-2,2, (self.c.steps+19)//20),20)
        self.done = False
        return self.observation()

    def observation(self):
        c=self.c
        return np.array([self.ego/c.max_speed, (self.lead-self.ego)/c.max_speed,
                         np.clip((self.gap-target_gap(self.ego,c))/100,-1,1),
                         self.accel/c.max_accel,self.previous_u], dtype=np.float32)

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
        applied=old_a+c.dt/(c.actuator_tau+c.dt)*(c.max_accel*u-old_a)
        self.ego=float(np.clip(old_ego+applied*c.dt,0,c.max_speed))
        self.lead=float(np.clip(old_lead+a_lead*c.dt,0,c.max_speed))
        # Trapezoidal integration; effective acceleration respects speed bounds.
        self.accel=(self.ego-old_ego)/c.dt
        jerk=(self.accel-old_a)/c.dt
        self.gap+=0.5*((old_lead-old_ego)+(self.lead-self.ego))*c.dt
        self.previous_u=u; self.n+=1
        terms,ttc=reward_terms(self.gap,self.ego,self.lead,jerk,self.accel,c)
        violation=self.gap<c.min_gap
        lost=self.gap>c.max_gap
        terminated=violation or lost
        truncated=self.n>=c.steps and not terminated
        reward=sum(terms.values()) + (-200 if violation else -50 if lost else 0)
        self.done=terminated or truncated
        info=dict(time=self.n*c.dt,gap=self.gap,target=target_gap(self.ego,c),
                  ego=self.ego,lead=self.lead,acceleration=self.accel,jerk=jerk,
                  ttc=ttc,violation=violation,lost=lost,success=truncated,**terms)
        return self.observation(),float(reward),terminated,truncated,info


def baseline(sim):
    """Simple PD following controller, with actuator saturation."""
    error=sim.gap-target_gap(sim.ego,sim.c)
    return np.array([np.clip((0.3*error+0.9*(sim.lead-sim.ego))/sim.c.max_accel,-1,1)],dtype=np.float32)
