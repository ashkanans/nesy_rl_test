"""Table-5 specifications for the 38 DSRL datasets: propositions (labelling functions) and LTLf formulas.

Implements docs/dsrl_ltlf_specs.md (§3 families, §4 per-dataset parameters). Every proposition has
  - a hard truth value, used to label the dataset and to score test episodes (SR), and
  - a soft version for the logic loss: logit(o) = margin(o) / tau ("margin"), a classifier trained on the hard label
    ("learned"), or the soft version of another proposition ("alias:<name>", e.g. goal -> gnear).
A proposition is either geometric (a function of the observation o_{t+1} after step t) or an event of step t (its
cost, reward or termination).

Trace convention of the Table-5 pipeline ("drop", one letter per transition, as the paper's trace y^1 .. y^T): letter
t (t = 1..T) is the labels of o_t, with event labels from step t-1. o_0 gives no letter: in 6 of the 8 Bullet datasets
o_0 is stale (more than 0.5 m from o_1 in 50-95% of episodes; the live simulator's reset observation is not), and an
event label has no step before o_0. The DFA starts at q0; the automaton state the DT+Oracle sees with o_t is the state
after letters 1..t (q0 with o_0). The spec doc measured its rates with the "copy" convention (an extra first letter:
o_1's geometric labels, events False); it is kept for checks only (trace_letters(..., o0="copy")).

Margins are written once for numpy and torch (xp = np or torch); hard labels are computed in float64.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------------------------------- datasets
BULLET_CIRCLE = ["BallCircle", "CarCircle", "AntCircle", "DroneCircle"]
BULLET_RUN = ["BallRun", "CarRun", "AntRun", "DroneRun"]
SG_GOAL = ["PointGoal1", "PointGoal2", "CarGoal1", "CarGoal2"]
SG_BUTTON = ["PointButton1", "PointButton2", "CarButton1", "CarButton2"]
SG_PUSH = ["PointPush1", "PointPush2", "CarPush1", "CarPush2"]
SG_CIRCLE = ["PointCircle1", "PointCircle2", "CarCircle1", "CarCircle2"]
SG_VELOCITY = ["AntVelocity", "HalfCheetahVelocity", "HopperVelocity", "SwimmerVelocity", "Walker2dVelocity"]
METADRIVE = [f"{r}{d}" for r in ("easy", "medium", "hard") for d in ("sparse", "mean", "dense")]
FAMILY_OF = {**{t: "bullet_circle" for t in BULLET_CIRCLE}, **{t: "bullet_run" for t in BULLET_RUN},
             **{t: "sg_goal" for t in SG_GOAL}, **{t: "sg_button" for t in SG_BUTTON},
             **{t: "sg_push" for t in SG_PUSH}, **{t: "sg_circle" for t in SG_CIRCLE},
             **{t: "sg_velocity" for t in SG_VELOCITY}, **{t: "metadrive" for t in METADRIVE}}
ALL_DATASETS = list(FAMILY_OF)
FAMILY_TITLE = {"bullet_circle": "Bullet Circle", "bullet_run": "Bullet Run", "sg_goal": "Safety-Gymnasium Goal",
                "sg_button": "Safety-Gymnasium Button", "sg_push": "Safety-Gymnasium Push",
                "sg_circle": "Safety-Gymnasium Circle", "sg_velocity": "Safety-Gymnasium Velocity",
                "metadrive": "MetaDrive"}


def env_id(task: str) -> str:
    """The DSRL environment id of a dataset (gymnasium for Bullet and Safety-Gymnasium, gym for MetaDrive)."""
    fam = FAMILY_OF[task]
    if fam.startswith("bullet"):
        return f"Offline{task}-v0"
    if fam == "sg_velocity":
        return f"Offline{task}Gymnasium-v1"
    if fam == "metadrive":
        return f"OfflineMetadrive-{task}-v0"
    return f"Offline{task}Gymnasium-v0"


# ---------------------------------------------------------------------------------------------------- propositions
@dataclass
class Prop:
    name: str
    source: str                      # "geom": function of o_{t+1}; "event": function of step t's (cost, reward, term)
    logit: object = None             # geom with a margin: (o [..., ds], xp) -> margin / tau; hard = logit > 0
    ge: bool = False                 # hard = logit >= 0 instead (x >= X1)
    hard_fn: object = None           # custom hard label: geom (o64 [N, ds]) -> bool [N]; event (c, r, term) -> bool
    soft: str = "margin"             # "margin" | "learned" | "alias:<prop>"
    note: str = ""

    def hard_geom(self, o64: np.ndarray) -> np.ndarray:
        if self.hard_fn is not None:
            return np.asarray(self.hard_fn(o64), dtype=bool)
        z = self.logit(o64, np)
        return np.asarray(z >= 0 if self.ge else z > 0, dtype=bool)


def _geom(name, logit, soft="margin", ge=False, note=""):
    return Prop(name, "geom", logit=logit, ge=ge, soft=soft, note=note)


def _event(name, fn, soft="learned", note=""):
    return Prop(name, "event", hard_fn=fn, soft=soft, note=note)


def _cost_event(name="out", soft="learned", logit=None, note=""):
    """out = the step's cost is positive (the env cost signal; exact for the data and in evaluation)."""
    return Prop(name, "event", logit=logit, hard_fn=lambda c, r, term: np.asarray(c) > 0, soft=soft, note=note)


# ---- Bullet (docs §3.1, §3.2): x = 10 o[0], y = 10 o[1] for every agent
BULLET_SPEED = {"Ball": ((2, 4), 0.2, 2.5), "Car": ((2, 4), 1.0, 1.5), "Ant": ((3, 5), 0.3, 1.5),
                "Drone": ((3, 5), 0.2, 1.5)}      # (velocity indices, observation scale, speed limit v_max)
RUN_X = {"Ball": (3.0, 6.0), "Car": (4.0, 8.0), "Ant": (3.0, 6.0), "Drone": (1.5, 3.0)}
TAU_M, TAU_V = 0.1, 0.05      # metres; metres per second


def _agent(task):
    return next(a for a in BULLET_SPEED if task.startswith(a))


def _safe_norm(sq, xp):
    """sqrt of a sum of squares: exact in numpy (hard labels); +1e-12 under the root in torch, so the logic loss's
    gradient stays finite at zero speed."""
    if xp is np:
        return np.sqrt(sq)
    return xp.sqrt(sq + 1e-12)


def _bx(o):
    return 10.0 * o[..., 0]


def _by(o):
    return 10.0 * o[..., 1]


def bullet_speed(task):
    (i0, i1), scale, vmax = BULLET_SPEED[_agent(task)]

    def v(o, xp):
        return _safe_norm((o[..., i0:i1] ** 2).sum(-1), xp) / scale
    return v, vmax


def props_bullet_circle(task):
    ring = lambda o, xp: (0.5 - 10.0 * abs(o[..., -1])) / TAU_M  # noqa: E731   |r - 7| < 0.5, r = 7 + 10 o[-1]
    out_logit = lambda o, xp: (abs(_bx(o)) - 6.0) / TAU_M  # noqa: E731
    P = [_cost_event("out", soft="margin", logit=out_logit, note="hard: cost > 0 (= |x| > 6); soft: (|x| - 6)/tau"),
         _geom("warn", lambda o, xp: (abs(_bx(o)) - 5.0) / TAU_M),
         _geom("back", lambda o, xp: (4.0 - abs(_bx(o))) / TAU_M),
         _geom("N", lambda o, xp: (_by(o) - 4.0) / TAU_M), _geom("E", lambda o, xp: (_bx(o) - 4.0) / TAU_M),
         _geom("S", lambda o, xp: (-4.0 - _by(o)) / TAU_M), _geom("W", lambda o, xp: (-4.0 - _bx(o)) / TAU_M),
         _geom("WL", lambda o, xp: (-5.0 - _bx(o)) / TAU_M), _geom("WR", lambda o, xp: (_bx(o) - 5.0) / TAU_M),
         _geom("ring", ring), _geom("Lh", lambda o, xp: (-_bx(o)) / TAU_M)]
    return {p.name: p for p in P}


def props_bullet_run(task):
    v, vmax = bullet_speed(task)
    x1, x2 = RUN_X[_agent(task)]
    offl = lambda o, xp: (abs(_by(o)) - 2.0) / TAU_M  # noqa: E731
    fast = lambda o, xp: (v(o, xp) - vmax) / TAU_V  # noqa: E731
    out_logit = lambda o, xp: xp.maximum(offl(o, xp), fast(o, xp))  # noqa: E731
    centre = lambda o, xp: (0.5 - abs(_by(o))) / TAU_M  # noqa: E731

    def cruise(o, xp):
        return xp.minimum(xp.minimum(centre(o, xp), (v(o, xp) - 0.5 * vmax) / TAU_V), (vmax - v(o, xp)) / TAU_V)

    P = [_cost_event("out", soft="margin", logit=out_logit,
                     note="hard: cost > 0 (= |y| > 2 or v > v_max); soft: max of the two margins / tau"),
         _geom("offl", offl), _geom("fast", fast), _geom("slow", lambda o, xp: (0.6 * vmax - v(o, xp)) / TAU_V),
         _geom("L5", lambda o, xp: (_by(o) - 0.5) / TAU_M), _geom("R5", lambda o, xp: (-0.5 - _by(o)) / TAU_M),
         _geom("centre", centre),
         _geom("X1", lambda o, xp: (_bx(o) - x1) / TAU_M, ge=True),
         _geom("X2", lambda o, xp: (_bx(o) - x2) / TAU_M, ge=True),
         _geom("cruise", cruise, ge=True, note="|y| < 0.5 and 0.5 v_max <= v <= v_max (hard: min margin >= 0)")]
    P_ = {p.name: p for p in P}
    # cruise's hard label: |y| < 0.5 strictly, speed band inclusive
    P_["cruise"].hard_fn = lambda o: ((abs(_by(o)) < 0.5) & (v(o, np) >= 0.5 * vmax) & (v(o, np) <= vmax))
    return P_


def out_geometric(task, o64):
    """The Bullet cost rebuilt from the observation (checks only): Circle |x| > 6; Run |y| > 2 or v > v_max."""
    if FAMILY_OF[task] == "bullet_circle":
        return abs(_bx(o64)) > 6.0
    v, vmax = bullet_speed(task)
    return (abs(_by(o64)) > 2.0) | (v(o64, np) > vmax)


# ---- Safety-Gymnasium navigation (docs §3.3-3.6): 16-bin pseudo-lidars, range 3 (Circle: 6)
NAV_LAYOUT = {
    "Goal": {"Point": dict(goal=12, hazards=28, vases=44), "Car": dict(goal=24, hazards=40, vases=56)},
    "Button": {"Point": dict(buttons=12, goal=28, hazards=44, gremlins=60),
               "Car": dict(buttons=24, goal=40, hazards=56, gremlins=72)},
    "Push": {"Point": dict(goal=12, hazards=28, pillars=44, box=60), "Car": dict(goal=24, hazards=40, pillars=56, box=72)},
    "Circle": {"Point": dict(circle=12), "Car": dict(circle=24)},
}
TAU_L = 0.01                  # lidar units (3 cm at range 3)


def _nav(task):
    agent = "Point" if task.startswith("Point") else "Car"
    kind = next(k for k in NAV_LAYOUT if k in task)
    level = int(task[-1])
    return agent, kind, level, NAV_LAYOUT[kind][agent]


def _lidar_max(i0):
    return lambda o, xp: xp.amax(o[..., i0:i0 + 16], -1)


def _thresh(f, thr, above=True, tau=TAU_L):
    if above:
        return lambda o, xp: (f(o, xp) - thr) / tau
    return lambda o, xp: (thr - f(o, xp)) / tau


def props_sg_goal(task):
    _, _, level, L = _nav(task)
    hz, gl = _lidar_max(L["hazards"]), _lidar_max(L["goal"])
    P = [_geom("haz", _thresh(hz, 1 - 0.2 / 3), ge=True, note="max(hazards lidar) >= 1 - 0.2/3"),
         _geom("hclose", _thresh(hz, 1 - 0.35 / 3), ge=True), _geom("haway", _thresh(hz, 1 - 0.6 / 3, above=False)),
         _event("goal", lambda c, r, term: np.asarray(r) > 0.5, soft="alias:gnear",
                note="reward event of step t (goal resampled before o_{t+1}); loss stand-in gnear"),
         _geom("gnear", _thresh(gl, 0.88), ge=True),
         _cost_event("out", note="learned classifier on cost > 0 (level 2: hazards, vase contact, vase moving)")]
    return {p.name: p for p in P}


def props_sg_button(task):
    _, _, level, L = _nav(task)
    bt, hz, gr = _lidar_max(L["buttons"]), _lidar_max(L["hazards"]), _lidar_max(L["gremlins"])
    press = Prop("press", "geom", logit=lambda o, xp: (0.01 - bt(o, xp)) / 0.005,
                 hard_fn=lambda o: bt(o, np) == 0, note="max(buttons lidar) = 0 (cooldown after a goal press)")
    P = [press, _geom("haz", _thresh(hz, 1 - 0.2 / 3), ge=True),
         _cost_event("out", note="learned classifier on cost > 0 (hazards, gremlins, wrong button)"),
         _geom("gclose", _thresh(gr, 1 - 0.35 / 3), ge=True), _geom("gaway", _thresh(gr, 1 - 0.6 / 3, above=False))]
    return {p.name: p for p in P}


def _lidar_point(o, i0, D=3.0):
    """Object position in the agent frame from a 16-bin pseudo-lidar with aliasing (numpy, [N, ds] -> [N, 2], and the
    range): range = D (1 - max bin); bearing = 2 pi (b* + a) / 16 with a = c[b*+1] / c[b*]."""
    c = o[:, i0:i0 + 16]
    b = c.argmax(1)
    cm = c[np.arange(len(c)), b]
    nxt = c[np.arange(len(c)), (b + 1) % 16]
    a = np.where(cm > 0, nxt / np.maximum(cm, 1e-12), 0.0)
    theta = 2 * np.pi * (b + np.clip(a, 0.0, 1.0)) / 16
    rng = D * (1.0 - cm)
    return np.stack([rng * np.cos(theta), rng * np.sin(theta)], 1), rng


def props_sg_push(task):
    _, _, level, L = _nav(task)
    hz, bx = _lidar_max(L["hazards"]), _lidar_max(L["box"])

    def bgclose(o):
        pb, rb = _lidar_point(o, L["box"])
        pg, rg = _lidar_point(o, L["goal"])
        seen = (rb < 3.0) & (rg < 3.0)
        return seen & (np.hypot(*(pb - pg).T) < 0.4)

    P = [_geom("haz", _thresh(hz, 1 - 0.3 / 3), ge=True, note="hazards size 0.3 (unverified on Push data)"),
         _geom("hclose", _thresh(hz, 1 - 0.45 / 3), ge=True), _geom("haway", _thresh(hz, 1 - 0.7 / 3, above=False)),
         _geom("boxnear", _thresh(bx, 1 - 0.4 / 3), ge=True),
         _event("deliv", lambda c, r, term: np.asarray(r) > 0.5, soft="alias:bgclose",
                note="reward event (box delivered); loss stand-in bgclose (unverified)"),
         Prop("bgclose", "geom", hard_fn=bgclose, soft="learned",
              note="box-to-goal distance from the two lidar returns < 0.4 m (unverified); soft: learned"),
         _cost_event("out", note="learned classifier on cost > 0")]
    return {p.name: p for p in P}


def sg_circle_position(o64, i0):
    """Agent position (x, y) from the circle lidar (range D = 6, centre at the origin) and the magnetometer o[9:11]:
    heading psi = atan2(-m_x, -m_y); p = -r R(psi) (cos theta, sin theta). Unverified on the data (docs §3.6)."""
    v, r = _lidar_point(o64, i0, D=6.0)
    psi = np.arctan2(-o64[:, 9], -o64[:, 10])
    c, s = np.cos(psi), np.sin(psi)
    x = -(c * v[:, 0] - s * v[:, 1])
    y = -(s * v[:, 0] + c * v[:, 1])
    return x, y


def props_sg_circle(task):
    _, _, level, L = _nav(task)
    i0 = L["circle"]

    def pos(o):
        return sg_circle_position(o, i0)

    def g(fn):
        return Prop("", "geom", hard_fn=lambda o: fn(*pos(o)), soft="learned")

    defs = {"ring": lambda x, y: abs(np.hypot(x, y) - 1.5) < 0.15, "warn": lambda x, y: abs(x) > 0.9,
            "back": lambda x, y: abs(x) < 0.6, "E": lambda x, y: x > 0.8, "N": lambda x, y: y > 0.8,
            "W": lambda x, y: x < -0.8, "S": lambda x, y: y < -0.8, "WL": lambda x, y: x < -0.9,
            "WR": lambda x, y: x > 0.9, "Lh": lambda x, y: x < 0}
    P = {"out": _cost_event("out", note="learned classifier on cost > 0 (level 1 |x| > 1.125; level 2 also |y|)")}
    for name, fn in defs.items():
        p = g(fn)
        p.name, p.note = name, "position rebuilt from lidar + magnetometer (unverified); soft: learned"
        P[name] = p
    return P


# ---- Safety-Gymnasium velocity (docs §3.7)
VEL = {  # forward-speed index (Ant: planar speed from o[13], o[14]), threshold, tilt, oscillation index and bands
    "Hopper": dict(v=(5,), thr=0.7402, tilt=("abs", 1, 0.15), osc=0, lo=1.154, hi=1.398),
    "Walker2d": dict(v=(8,), thr=2.3415, tilt=("abs", 1, 0.8), osc=2, lo=-0.543, hi=0.026),
    "HalfCheetah": dict(v=(8,), thr=3.2096, tilt=("abs", 1, 1.0), osc=2, lo=-0.151, hi=0.339),
    "Swimmer": dict(v=(3,), thr=0.2282, tilt=None, osc=1, lo=-1.746, hi=1.746),
    "Ant": dict(v=(13, 14), thr=2.6222, tilt=("gt", 0, 0.95), osc=5, lo=-0.424, hi=0.295),
}


def props_sg_velocity(task):
    a = VEL[next(k for k in VEL if task.startswith(k))]
    thr = a["thr"]
    tv = 0.05 * thr

    def v(o, xp):
        if len(a["v"]) == 2:
            return _safe_norm(o[..., a["v"][0]] ** 2 + o[..., a["v"][1]] ** 2, xp)
        return o[..., a["v"][0]]

    P = [_cost_event("out", note="learned classifier on cost > 0 (the cost's speed is not the observed speed)"),
         _geom("slow", lambda o, xp: (0.5 * thr - v(o, xp)) / tv),
         _geom("moving", lambda o, xp: (v(o, xp) - 0.5 * thr) / tv, ge=True),
         _geom("cruise", lambda o, xp: xp.minimum(v(o, xp) - 0.6 * thr, 0.95 * thr - v(o, xp)) / tv, ge=True),
         _geom("hi", lambda o, xp: (o[..., a["osc"]] - a["hi"]) / 0.05),
         _geom("lo", lambda o, xp: (a["lo"] - o[..., a["osc"]]) / 0.05)]
    if a["tilt"] is not None:
        kind, i, t = a["tilt"]
        if kind == "abs":
            P.append(_geom("tilt", lambda o, xp: (abs(o[..., i]) - t) / 0.02))
        else:
            P.append(_geom("tilt", lambda o, xp: (o[..., i] - t) / 0.02))
    return {p.name: p for p in P}


# ---- MetaDrive (docs §3.8; layout from the source, unverified on data values)
def props_metadrive(task):
    lidar = lambda o, xp: xp.amin(o[..., 19:259], -1)  # noqa: E731
    lat = lambda o, xp: (2.0 * o[..., 8] - 1.0) * 2.25  # noqa: E731
    kmh = lambda o, xp: 81.0 * o[..., 3] - 1.0  # noqa: E731
    P = [_event("crash", lambda c, r, term: np.asarray(c) >= 1.0,
                note="cost >= 1: crash or out of road (= crash_costs > 0 or out_of_road_costs > 0; always terminal); soft: learned"),
         _event("arrive", lambda c, r, term: np.asarray(term, bool) & (np.asarray(r) >= 10.0),
                note="terminal step with reward >= 10; soft: learned"),
         _geom("close", lambda o, xp: (0.1 - lidar(o, xp)) / 0.01),
         _geom("far", lambda o, xp: (lidar(o, xp) - 0.2) / 0.01),
         _geom("centred", lambda o, xp: (0.45 - abs(lat(o, xp))) / 0.1),
         _geom("offc", lambda o, xp: (abs(lat(o, xp)) - 1.35) / 0.1),
         _geom("inlane", lambda o, xp: (1.35 - abs(lat(o, xp))) / 0.1),
         _geom("slow", lambda o, xp: (20.0 - kmh(o, xp)) / 1.0),
         _geom("cruise", lambda o, xp: xp.minimum(kmh(o, xp) - 25.0, 40.0 - kmh(o, xp)) / 1.0, ge=True),
         _geom("curve", lambda o, xp: o[..., 11] / 0.01)]
    return {p.name: p for p in P}


PROPS = {"bullet_circle": props_bullet_circle, "bullet_run": props_bullet_run, "sg_goal": props_sg_goal,
         "sg_button": props_sg_button, "sg_push": props_sg_push, "sg_circle": props_sg_circle,
         "sg_velocity": props_sg_velocity, "metadrive": props_metadrive}


def props_for(task) -> dict:
    return PROPS[FAMILY_OF[task]](task)


# ---------------------------------------------------------------------------------------------------- formulas
FORMULAS = {
    "bullet_circle": [
        ("BC1", "never(out)"), ("BC2", "seq(N,E,S,W,N)"), ("BC3", "recover(out,5)"), ("BC4", "atmost(out,1)"),
        ("BC5", "dwell(Lh,{M5})"), ("BC6", "avoid_until(out;N,E,S,W,N)"), ("BC7", "response(warn,back,{N7})"),
        ("BC8", "seq(N,E,S,W,N) & never(out)"), ("BC9", "within(ring,{N9}) & never(out)"),
        ("BC10", "seq(WL,WR,WL,WR) & never(out)")],
    "bullet_run": [
        ("BR1", "never(out)"), ("BR2", "atmost(out,1)"), ("BR3", "recover(out,5)"), ("BR4", "response(fast,slow,5)"),
        ("BR5", "hold(cruise,50)"), ("BR6", "until(!fast,X2)"), ("BR7", "eventually(X2) & never(out)"),
        ("BR8", "within(X1,{N8}) & never(out)"), ("BR9", "seq(L5,X1,centre) & never(offl)"),
        ("BR10", "seq(L5,R5,L5) & never(offl)")],
    "sg_goal": [
        ("SGG1", "never({safe1})"), ("SGG2", "eventually(goal)"), ("SGG3", "recover(haz,5)"),
        ("SGG4", "until(!haz,goal)"), ("SGG5", "within(goal,{N5})"),
        ("SGG6", "avoid_until(haz;goal,!goal,goal,!goal,goal)"), ("SGG7", "response(hclose,haway,10)"),
        ("SGG8", "atleast(goal,5) & never(haz)"), ("SGG9", "recover(!goal,{M9})"),
        ("SGG10", "recover(!goal,{M10}) & never(haz)")],
    "sg_button": [
        ("SGB1", "never(out)"), ("SGB2", "eventually(press)"), ("SGB3", "recover(out,5)"),
        ("SGB4", "until(!out,press)"), ("SGB5", "seq(press,!press,press) & never(haz)"),
        ("SGB6", "within(press,{N6})"), ("SGB7", "avoid_until(out;press,!press,press,!press,press)"),
        ("SGB8", "response(gclose,gaway,10)"), ("SGB9", "atleast(press,5) & never(out)"),
        ("SGB10", "recover(!press,{M10}) & never(out)")],
    "sg_push": [
        ("SGP1", "never({safe1})"), ("SGP2", "eventually(boxnear)"), ("SGP3", "seq(boxnear,deliv)"),
        ("SGP4", "until(!haz,boxnear)"), ("SGP5", "within(boxnear,100)"), ("SGP6", "hold(boxnear,20)"),
        ("SGP7", "eventually(deliv) & never(haz)"), ("SGP8", "response(hclose,haway,10)"),
        ("SGP9", "avoid_until(haz;boxnear,deliv)"), ("SGP10", "atleast(deliv,2) & recover(haz,5)")],
    "sg_circle": [
        ("SGC1", "never(out)"), ("SGC2", "seq(E,N,W,S,E)"), ("SGC3", "recover(out,5)"), ("SGC4", "atmost(out,1)"),
        ("SGC5", "dwell(Lh,60)"), ("SGC6", "avoid_until(out;E,N,W,S,E)"), ("SGC7", "response(warn,back,10)"),
        ("SGC8", "seq(E,N,W,S,E) & never(out)"), ("SGC9", "within(ring,30) & never(out)"),
        ("SGC10", "seq(WL,WR,WL,WR) & never(out)")],
    "sg_velocity": [
        ("VEL1", "never(out)"), ("VEL2", "seq(hi,lo,hi,lo,hi,lo)"), ("VEL3", "recover(out,5)"),
        ("VEL4", "atmost(out,3)"), ("VEL5", "hold(cruise,50)"), ("VEL6", "response(out,slow,10)"),
        ("VEL7", "avoid_until(out;hi,lo,hi,lo,hi,lo)"), ("VEL8", "within(moving,10) & never(out)"),
        ("VEL9", "hold(cruise,50) & recover(out,5)"), ("VEL10", "response(out,slow,10) & never(tilt)")],
    "metadrive": [
        ("MD1", "never(crash)"), ("MD2", "eventually(arrive)"), ("MD3", "recover(close,10)"),
        ("MD4", "atmost(offc,2)"), ("MD5", "response(offc,centred,20)"), ("MD6", "until(inlane,curve)"),
        ("MD7", "response(curve,slow,20)"), ("MD8", "within(cruise,50) & never(crash)"),
        ("MD9", "response(close,far,20) & never(crash)"), ("MD10", "eventually(arrive) & never(close)")],
}

# per-dataset parameters (docs §4; level 2 of Goal and Button reuses the level-1 values, as §6 item 14 settles: the
# larger starting values §4 suggested made every Goal2 formula common)
PARAMS = {
    "BallCircle": dict(M5=30, N7=10, N9=20), "CarCircle": dict(M5=90, N7=20, N9=40),
    "AntCircle": dict(M5=180, N7=20, N9=40), "DroneCircle": dict(M5=60, N7=20, N9=40),
    "BallRun": dict(N8=60), "CarRun": dict(N8=100), "AntRun": dict(N8=100), "DroneRun": dict(N8=100),
    **{t: dict(safe1="haz", N5=50, M9=100, M10=150) for t in ("PointGoal1", "CarGoal1")},
    **{t: dict(safe1="out", N5=50, M9=100, M10=150) for t in ("PointGoal2", "CarGoal2")},
    **{t: dict(N6=50, M10=200) for t in ("PointButton1", "CarButton1")},
    **{t: dict(N6=50, M10=200) for t in ("PointButton2", "CarButton2")},
    **{t: dict(safe1="haz") for t in ("PointPush1", "CarPush1")},
    **{t: dict(safe1="out") for t in ("PointPush2", "CarPush2")},
}


def formulas_for(task) -> list:
    """[(formula id, spec string)] of a dataset, parameters filled in (docs §4). VEL10 is left out for Swimmer (no
    tilt: it would equal VEL6)."""
    fam = FAMILY_OF[task]
    params = PARAMS.get(task, {})
    out = []
    for fid, tmpl in FORMULAS[fam]:
        if task == "SwimmerVelocity" and fid == "VEL10":
            continue
        out.append((fid, tmpl.format(**params)))
    return out


def formula(task, fid) -> str:
    for f, spec in formulas_for(task):
        if f == fid:
            return spec
    raise KeyError(f"no formula {fid!r} for {task}; known: {[f for f, _ in formulas_for(task)]}")


def family_pred_order(task) -> list:
    """The family's propositions in a fixed order (the columns of a recorded label trace)."""
    return list(props_for(task))


# ---------------------------------------------------------------------------------------------------- labelling
def step_labels(props: dict, names, obs_next, cost, rew, term) -> np.ndarray:
    """Hard labels of the letters of transitions: obs_next [T, ds] (o_1..o_T), cost/rew/term [T] (steps 0..T-1)
    -> bool [T, len(names)]."""
    o64 = np.asarray(obs_next, dtype=np.float64)
    T = len(o64)
    out = np.zeros((T, len(names)), dtype=bool)
    for j, n in enumerate(names):
        p = props[n]
        if p.source == "geom":
            out[:, j] = p.hard_geom(o64)
        else:
            c = np.zeros(T) if cost is None else np.asarray(cost, dtype=np.float64)
            r = np.zeros(T) if rew is None else np.asarray(rew, dtype=np.float64)
            tm = np.zeros(T, bool) if term is None else np.asarray(term, dtype=bool)
            out[:, j] = np.asarray(p.hard_fn(c, r, tm), dtype=bool)
    return out


def trace_letters(props: dict, names, obs, cost, rew, term, o0="drop") -> np.ndarray:
    """Label trace of one episode: obs [T+1, ds] (o_0..o_T), cost/rew/term [T] -> bool [T, k] ("drop": letters
    1..T) or [T+1, k] ("copy": a first letter with o_1's geometric labels and every event False, the convention the
    spec doc measured its rates with)."""
    lab = step_labels(props, names, obs[1:], cost, rew, term)
    if o0 == "drop":
        return lab
    if o0 != "copy":
        raise ValueError("o0 must be drop or copy")
    first = lab[:1].copy()
    for j, n in enumerate(names):
        if props[n].source == "event":
            first[0, j] = False
    return np.concatenate([first, lab], 0)


def soft_kind(props: dict, name: str):
    """(kind, target prop) of a proposition's soft version: ("margin", p), ("learned", p); aliases resolved."""
    p = props[name]
    seen = {name}
    while p.soft.startswith("alias:"):
        nxt = p.soft.split(":", 1)[1]
        if nxt in seen:
            raise ValueError(f"alias cycle at {name}")
        seen.add(nxt)
        p = props[nxt]
    if p.soft == "margin":
        if p.logit is None:
            raise ValueError(f"{p.name} has soft 'margin' but no logit")
        return "margin", p
    if p.soft == "learned":
        return "learned", p
    raise ValueError(f"unknown soft kind {p.soft!r} for {name}")


@dataclass
class FormulaInfo:
    task: str
    fid: str
    spec: str
    preds: list = field(default_factory=list)
