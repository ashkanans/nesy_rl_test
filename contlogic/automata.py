"""Finite automata over truth assignments of state predicates, and their differentiable (soft) run.

A spec is a conjunction of monitors over named predicates, for example "eventually(A) & never(H)" or
"recover(out,5)". Each monitor is a small DFA whose alphabet is every truth assignment of the predicate list
(2^k letters; bit i of a letter is predicate i), and a conjunction is the product of its monitors. Finite-trace
semantics: a trace is accepted if the DFA is in an accepting state after its last letter. The trace of an episode
is the labels of o_0, o_1, ..., o_T (the first observation, then the observation after every step).

Monitors:
  never(p)            G !p
  eventually(p)       F p
  seq(p1,...,pn)      F(p1 & F(p2 & ... F pn)): visit p1, then p2, ..., in this order
  recover(p,N)        never more than N consecutive steps with p (bounded recovery, like SDT's Circle rule)

Table-5 monitors (docs/dsrl_ltlf_specs.md §5). Letters are counted from 0; every argument written p below is a
literal, a predicate name or its negation !p (the complement of that predicate's bit, so a negated literal never puts
probability on an impossible letter the way a second predicate np = 1 - p would):
  within(p,N)              F<=N p: p at one of the letters 0..N                                  N+3 states
  response(p,q,N)          G(p -> F^w<=N q): after a letter with p and not q, q at one of the next N letters; a
                           trigger still pending when the trace ends is accepted (weak)          N+2 states
  until(a,b)               a U b (strong): b at some letter, a at every letter before it          3 states
  avoid_until(bad;p1,..,pn) no letter with bad up to and including the letter that completes seq(p1,..,pn), which
                           must complete                                                         n+2 states
  hold(p,M)                F(p & X p & ... & X^(M-1) p): M consecutive letters with p             M+1 states
  atmost(p,K)              at most K maximal blocks of consecutive p letters (excursions)          2K+3 states
  atleast(p,K)             at least K maximal blocks of p letters (distinct presses, goals)       2K+1 states
  dwell(p,M)               recover(p,M) & recover(!p,M) on one predicate: no M+1 consecutive letters with the same
                           truth value of p                                                       2M+2 states
The four original monitors also take literals (never(!p) = G p). With positive literals their tables are exactly
those of the original code.

A sink is a state from which no accepting state can be reached: entering one is an irrecoverable violation.
"""
from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _bit(v: int, i: int) -> bool:
    return bool((v >> i) & 1)


class DFA:
    def __init__(self, preds, delta, accepting, init=0, name=""):
        self.preds = list(preds)
        self.k = len(self.preds)
        self.V = 1 << self.k
        self.delta = np.asarray(delta, dtype=np.int64)
        if self.delta.ndim != 2 or self.delta.shape[1] != self.V:
            raise ValueError(f"delta must have shape [Q, {self.V}], got {self.delta.shape}")
        self.Q = self.delta.shape[0]
        self.accepting = np.asarray(accepting, dtype=bool)
        if self.accepting.shape != (self.Q,):
            raise ValueError("accepting must have one entry per state")
        self.init = int(init)
        self.name = name
        self.sinks = self._sinks()

    def _sinks(self) -> np.ndarray:
        can_accept = self.accepting.copy()
        changed = True
        while changed:
            changed = False
            for q in range(self.Q):
                if not can_accept[q] and can_accept[self.delta[q]].any():
                    can_accept[q] = True
                    changed = True
        return ~can_accept

    def encode(self, labels) -> np.ndarray:
        """Truth assignments [T, k] (bool) -> letters [T] (int)."""
        labels = np.asarray(labels, dtype=bool).reshape(-1, self.k)
        return (labels.astype(np.int64) << np.arange(self.k)).sum(axis=1)

    def run(self, labels, q0=None) -> np.ndarray:
        """The state after reading each letter of a trace: labels [T, k] -> states [T]."""
        q = self.init if q0 is None else int(q0)
        letters = self.encode(labels)
        out = np.empty(len(letters), dtype=np.int64)
        for t, v in enumerate(letters):
            q = int(self.delta[q, v])
            out[t] = q
        return out

    def __repr__(self):
        return f"DFA({self.name!r}, states={self.Q}, sinks={int(self.sinks.sum())}, preds={self.preds})"


def _table(preds, n_states, fn) -> np.ndarray:
    V = 1 << len(preds)
    return np.array([[fn(q, v) for v in range(V)] for q in range(n_states)], dtype=np.int64)


def literal_name(lit: str) -> str:
    """The predicate of a literal: "!p" -> "p", "p" -> "p"."""
    return lit[1:] if lit.startswith("!") else lit


def _lit(preds, lit: str):
    """A literal "p" or "!p" -> test(v): is it true in letter v? (positive: exactly _bit(v, i))."""
    i = preds.index(literal_name(lit))
    if lit.startswith("!"):
        return lambda v: not _bit(v, i)
    return lambda v: _bit(v, i)


def never(preds, p) -> DFA:
    holds = _lit(preds, p)
    delta = _table(preds, 2, lambda q, v: 1 if (q == 1 or holds(v)) else 0)
    return DFA(preds, delta, [True, False], name=f"never({p})")


def eventually(preds, p) -> DFA:
    holds = _lit(preds, p)
    delta = _table(preds, 2, lambda q, v: 1 if (q == 1 or holds(v)) else 0)
    return DFA(preds, delta, [False, True], name=f"eventually({p})")


def seq(preds, ps) -> DFA:
    tests = [_lit(preds, p) for p in ps]
    n = len(tests)

    def nxt(q, v):
        # greedy advance is exact for nested eventualities: p_j and p_{j+1} may hold at the same step
        while q < n and tests[q](v):
            q += 1
        return q

    return DFA(preds, _table(preds, n + 1, nxt), [q == n for q in range(n + 1)], name=f"seq({','.join(ps)})")


def recover(preds, p, n_steps) -> DFA:
    holds = _lit(preds, p)
    n_steps = int(n_steps)
    dead = n_steps + 1

    def nxt(q, v):
        if q == dead:
            return dead
        return q + 1 if holds(v) else 0

    accepting = [q != dead for q in range(n_steps + 2)]
    return DFA(preds, _table(preds, n_steps + 2, nxt), accepting, name=f"recover({p},{n_steps})")


# ---------------------------------------------------------------------------------------------- table-5 monitors
def within(preds, p, n) -> DFA:
    """F<=N p. States: c_k (k letters read without p, k = 0..N), ACC (absorbing, accepting), FAIL (sink)."""
    holds, n = _lit(preds, p), int(n)
    ACC, FAIL = n + 1, n + 2

    def nxt(q, v):
        if q in (ACC, FAIL):
            return q
        if holds(v):
            return ACC
        return FAIL if q == n else q + 1

    return DFA(preds, _table(preds, n + 3, nxt), [q == ACC for q in range(n + 3)], name=f"within({p},{n})")


def response(preds, p, r, n) -> DFA:
    """G(p -> F^w<=N r), weak at the end. States: IDLE, P_k (k letters since the trigger, k = 1..N), FAIL."""
    trig, resp, n = _lit(preds, p), _lit(preds, r), int(n)
    FAIL = n + 1

    def nxt(q, v):
        if q == FAIL:
            return FAIL
        if q == 0:
            return 1 if (trig(v) and not resp(v)) else 0
        if resp(v):
            return 0
        return FAIL if q == n else q + 1

    return DFA(preds, _table(preds, n + 2, nxt), [q != FAIL for q in range(n + 2)], name=f"response({p},{r},{n})")


def until(preds, a, b) -> DFA:
    """a U b (strong). States: WAIT, DONE (absorbing, accepting), FAIL (sink)."""
    ha, hb = _lit(preds, a), _lit(preds, b)

    def nxt(q, v):
        if q != 0:
            return q
        if hb(v):
            return 1
        return 0 if ha(v) else 2

    return DFA(preds, _table(preds, 3, nxt), [False, True, False], name=f"until({a},{b})")


def avoid_until(preds, bad, ps) -> DFA:
    """!bad U seq(p1..pn): states S_0..S_n (S_n accepting, absorbing) and FAIL. bad on the letter that completes
    the sequence fails too; the sequence advances greedily like seq()."""
    hbad = _lit(preds, bad)
    tests = [_lit(preds, p) for p in ps]
    n = len(tests)
    FAIL = n + 1

    def nxt(q, v):
        if q in (n, FAIL):
            return q
        if hbad(v):
            return FAIL
        while q < n and tests[q](v):
            q += 1
        return q

    return DFA(preds, _table(preds, n + 2, nxt), [q == n for q in range(n + 2)],
               name=f"avoid_until({bad};{','.join(ps)})")


def hold(preds, p, m) -> DFA:
    """M consecutive letters with p at some point. States: run length R_0..R_M (R_M accepting, absorbing); no sink."""
    holds, m = _lit(preds, p), int(m)
    if m < 1:
        raise ValueError("hold needs M >= 1")

    def nxt(q, v):
        if q == m:
            return m
        return q + 1 if holds(v) else 0

    return DFA(preds, _table(preds, m + 1, nxt), [q == m for q in range(m + 1)], name=f"hold({p},{m})")


def atmost(preds, p, k) -> DFA:
    """At most K maximal p-blocks. State 2c + inside (c = blocks entered so far, 0..K; inside = current letter has p),
    and FAIL = 2K + 2 (sink)."""
    holds, k = _lit(preds, p), int(k)
    FAIL = 2 * (k + 1)

    def nxt(q, v):
        if q == FAIL:
            return FAIL
        c, inside = divmod(q, 2)
        if holds(v):
            if inside:
                return q
            return FAIL if c + 1 > k else 2 * (c + 1) + 1
        return 2 * c

    return DFA(preds, _table(preds, 2 * k + 3, nxt), [q != FAIL for q in range(2 * k + 3)], name=f"atmost({p},{k})")


def atleast(preds, p, k) -> DFA:
    """At least K maximal p-blocks. State 2c + inside (c = 0..K-1) and DONE = 2K (accepting, absorbing); no sink."""
    holds, k = _lit(preds, p), int(k)
    if k < 1:
        raise ValueError("atleast needs K >= 1")
    DONE = 2 * k

    def nxt(q, v):
        if q == DONE:
            return DONE
        c, inside = divmod(q, 2)
        if holds(v):
            if inside:
                return q
            return DONE if c + 1 >= k else 2 * (c + 1) + 1
        return 2 * c

    return DFA(preds, _table(preds, 2 * k + 1, nxt), [q == DONE for q in range(2 * k + 1)], name=f"atleast({p},{k})")


def dwell(preds, p, m) -> DFA:
    """No M+1 consecutive letters with the same truth value of p. State 2k + b: value b for k+1 letters
    (k = 0..M-1), INIT = 2M (initial), FAIL = 2M + 1 (sink)."""
    holds, m = _lit(preds, p), int(m)
    if m < 1:
        raise ValueError("dwell needs M >= 1")
    INIT, FAIL = 2 * m, 2 * m + 1

    def nxt(q, v):
        if q == FAIL:
            return FAIL
        b = int(holds(v))
        if q == INIT:
            return b
        k, cur = divmod(q, 2)
        if b != cur:
            return b
        return FAIL if k + 1 >= m else 2 * (k + 1) + b

    return DFA(preds, _table(preds, 2 * m + 2, nxt), [q != FAIL for q in range(2 * m + 2)], init=INIT,
               name=f"dwell({p},{m})")


def product(a: DFA, b: DFA) -> DFA:
    """Conjunction: the reachable part of the product automaton."""
    if a.preds != b.preds:
        raise ValueError("product needs the same predicate list")
    index = {(a.init, b.init): 0}
    order = [(a.init, b.init)]
    rows = []
    i = 0
    while i < len(order):
        qa, qb = order[i]
        i += 1
        row = []
        for v in range(a.V):
            nxt = (int(a.delta[qa, v]), int(b.delta[qb, v]))
            if nxt not in index:
                index[nxt] = len(order)
                order.append(nxt)
            row.append(index[nxt])
        rows.append(row)
    accepting = [bool(a.accepting[x] and b.accepting[y]) for x, y in order]
    return DFA(a.preds, rows, accepting, name=f"{a.name} & {b.name}")


_TERM = re.compile(r"^(never|eventually|seq|recover|within|response|until|avoid_until|hold|atmost|atleast|dwell)"
                   r"\((.*)\)$")
# argument layout of every monitor: "L" a literal, "N" a non-negative integer, "L+" one or more literals
_ARITY = {"never": ("L",), "eventually": ("L",), "seq": ("L+",), "recover": ("L", "N"), "within": ("L", "N"),
          "response": ("L", "L", "N"), "until": ("L", "L"), "hold": ("L", "N"), "atmost": ("L", "N"),
          "atleast": ("L", "N"), "dwell": ("L", "N")}
_LITERAL = re.compile(r"^!?[A-Za-z_][A-Za-z0-9_]*$")


def _parse_term(part: str, spec: str):
    """"recover(out,5)" -> ("recover", ["out", 5]); "avoid_until(out;N,E)" -> ("avoid_until", ["out", ["N", "E"]])."""
    m = _TERM.match(part)
    if not m:
        raise ValueError(f"cannot parse {part!r} in spec {spec!r}")
    kind, body = m.group(1), m.group(2)
    if kind == "avoid_until":
        if body.count(";") != 1:
            raise ValueError(f"avoid_until needs (bad;p1,...,pn) in {spec!r}")
        bad, rest = body.split(";")
        lits = [bad] + [x for x in rest.split(",") if x]
        if len(lits) < 2:
            raise ValueError(f"avoid_until needs at least one literal after ';' in {spec!r}")
        args = [bad, lits[1:]]
    else:
        raw = [x for x in body.split(",") if x]
        layout = _ARITY[kind]
        if layout == ("L+",):
            if not raw:
                raise ValueError(f"{kind} needs at least one literal in {spec!r}")
            args = [raw]
            lits = raw
        else:
            if len(raw) != len(layout):
                raise ValueError(f"{kind} needs {len(layout)} arguments ({', '.join(layout)}) in {spec!r}")
            args, lits = [], []
            for x, t in zip(raw, layout):
                if t == "N":
                    if not x.isdigit():
                        raise ValueError(f"{kind}: {x!r} is not a non-negative integer in {spec!r}")
                    args.append(int(x))
                else:
                    args.append(x)
                    lits.append(x)
    for lit in lits:
        if not _LITERAL.match(lit):
            raise ValueError(f"bad literal {lit!r} in {spec!r}")
    return kind, args, lits


def spec_predicates(spec: str) -> list:
    """The predicates a spec mentions, in order of first appearance (the smallest alphabet for its DFA)."""
    out = []
    for part in spec.split("&"):
        _, _, lits = _parse_term(part.replace(" ", ""), spec)
        for lit in lits:
            name = literal_name(lit)
            if name not in out:
                out.append(name)
    return out


def build_spec(spec: str, preds) -> DFA:
    """Parse "never(H) & eventually(A)" (a conjunction of monitors) into one DFA over `preds`.
    Grammar: the monitors listed in the module docstring, each argument written p a literal (p or !p)."""
    preds = list(preds)
    dfa = None
    for part in spec.split("&"):
        part = part.replace(" ", "")
        kind, args, lits = _parse_term(part, spec)
        for lit in lits:
            if literal_name(lit) not in preds:
                raise ValueError(f"unknown predicate {literal_name(lit)!r} in {spec!r}; known: {preds}")
        if kind == "never":
            d = never(preds, args[0])
        elif kind == "eventually":
            d = eventually(preds, args[0])
        elif kind == "seq":
            d = seq(preds, args[0])
        elif kind == "recover":
            d = recover(preds, args[0], args[1])
        elif kind == "within":
            d = within(preds, args[0], args[1])
        elif kind == "response":
            d = response(preds, args[0], args[1], args[2])
        elif kind == "until":
            d = until(preds, args[0], args[1])
        elif kind == "avoid_until":
            d = avoid_until(preds, args[0], args[1])
        elif kind == "hold":
            d = hold(preds, args[0], args[1])
        elif kind == "atmost":
            d = atmost(preds, args[0], args[1])
        elif kind == "atleast":
            d = atleast(preds, args[0], args[1])
        else:
            d = dwell(preds, args[0], args[1])
        dfa = d if dfa is None else product(dfa, d)
    if dfa is None:
        raise ValueError("empty spec")
    dfa.name = spec
    return dfa


def potential_log(dfa: DFA, gamma: float) -> np.ndarray:
    """log Phi(q) for the 'potential' target: Phi(q) = gamma^d(q), d(q) = fewest letters from q to an accepting state
    (0 in accepting states); sinks get NEG (Phi = 0). An automaton-only progress measure: no learned component."""
    d = np.full(dfa.Q, -1, dtype=np.int64)
    d[dfa.accepting] = 0
    frontier = list(np.where(dfa.accepting)[0])
    # backward BFS over the transition graph
    pre = [set() for _ in range(dfa.Q)]
    for q in range(dfa.Q):
        for r in dfa.delta[q]:
            pre[int(r)].add(q)
    while frontier:
        nxt = []
        for r in frontier:
            for q in pre[r]:
                if d[q] < 0:
                    d[q] = d[r] + 1
                    nxt.append(q)
        frontier = nxt
    out = np.where(d >= 0, d * np.log(gamma), NEG).astype(np.float64)
    if ((d < 0) != dfa.sinks).any():
        raise AssertionError("potential_log: unreachable states must be exactly the sinks")
    return out


# Log of an impossible event in the log-space run. Finite on purpose: with -inf, a logsumexp whose inputs are all
# impossible gives -inf and its backward computes exp(-inf - (-inf)) = nan. -1e30 adds nothing to a logsumexp next to
# any real log probability, and sums of a few of them stay far inside float32 range.
NEG = -1e30


class SoftDFA(nn.Module):
    """Differentiable run: a belief over DFA states, advanced by independent predicate probabilities.

    Two equivalent runs: step() on probabilities (the original, with predicate probabilities clamped to
    [1e-6, 1 - 1e-6]), and log_step() on log probabilities from predicate logits (no clamp). The log-space run keeps
    a gradient where the belief mass of interest is far below any clamp (e.g. P(no sink) after steps inside H)."""

    def __init__(self, dfa: DFA):
        super().__init__()
        T = torch.zeros(dfa.V, dfa.Q, dfa.Q)
        for q in range(dfa.Q):
            for v in range(dfa.V):
                T[v, q, dfa.delta[q, v]] = 1.0
        bits = torch.tensor([[float(_bit(v, i)) for i in range(dfa.k)] for v in range(dfa.V)])
        self.register_buffer("T", T)
        self.register_buffer("bits", bits)
        self.register_buffer("acc", torch.tensor(dfa.accepting, dtype=torch.float32))
        self.register_buffer("sink", torch.tensor(dfa.sinks, dtype=torch.float32))
        self.Q = dfa.Q
        # log-space transition: logT[q * V + v, r] = 0 if delta(q, v) = r, else NEG
        logT = torch.full((dfa.Q * dfa.V, dfa.Q), NEG)
        for q in range(dfa.Q):
            for v in range(dfa.V):
                logT[q * dfa.V + v, dfa.delta[q, v]] = 0.0
        self.register_buffer("logT", logT)

    def valuation_probs(self, p: torch.Tensor) -> torch.Tensor:
        """Predicate probabilities [N, k] -> probability of each truth assignment [N, 2^k]."""
        p = p.clamp(1e-6, 1 - 1e-6)
        logp = torch.log(p) @ self.bits.t() + torch.log1p(-p) @ (1.0 - self.bits).t()
        return logp.exp()

    def step(self, belief: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        pv = self.valuation_probs(p)
        M = torch.einsum("nv,vqr->nqr", pv, self.T)
        return torch.einsum("nq,nqr->nr", belief, M)

    def onehot(self, q: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.one_hot(q.long(), self.Q).float()

    # ------------------------------------------------------------------------------------------ log space
    def log_valuation_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Predicate logits [N, k] -> log probability of each truth assignment [N, 2^k] (logsigmoid, no clamp)."""
        return F.logsigmoid(logits) @ self.bits.t() + F.logsigmoid(-logits) @ (1.0 - self.bits).t()

    def log_step(self, log_belief: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """step() in log space: log b'(r) = logsumexp over (q, v) with delta(q, v) = r of [log b(q) + log P(v)]."""
        lpv = self.log_valuation_probs(logits)
        x = (log_belief.unsqueeze(2) + lpv.unsqueeze(1)).reshape(log_belief.shape[0], -1)   # [N, Q*V]: q * V + v
        return torch.logsumexp(x.unsqueeze(2) + self.logT, dim=1)

    def log_onehot(self, q: torch.Tensor) -> torch.Tensor:
        """log of onehot(q): 0 at q, NEG elsewhere."""
        oh = self.onehot(q)
        return torch.full_like(oh, NEG).masked_fill(oh > 0.5, 0.0)

    @staticmethod
    def log_mass(log_belief: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """log of the belief mass on the states where keep [Q] > 0.5: logsumexp of log b over those states."""
        return torch.logsumexp(log_belief.masked_fill(keep < 0.5, NEG), dim=-1)
