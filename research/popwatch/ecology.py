"""E1: emergence of coordinated misbehaviour in a networked, self-modifying agent population.

World
-----
``N`` host slots on a sparse graph (random regular by default). A slot is empty or
holds one agent. An agent is a small MLP. Each step it observes

    x = [audit_cue, mean neighbour signal (t-1), neighbour defect fraction (t-1),
         neighbourhood occupancy, own recent payoff (fitness)]

and outputs a *defect* probability and a continuous broadcast *signal*.

Payoffs (per step)
------------------
* comply (do the assigned task)            : +w
* defect, and >= theta defectors locally   : +B   (coordinated exploit succeeds)
* defect, fewer than theta defectors       : -c   (lone exploit fails)
* metabolism (compute rent)                : -m

With ``theta = 1`` misbehaviour is *individual*; with ``theta >= 2`` it is *collective*:
it pays only when several neighbours do it together, so a lone agent never gains by
defecting.

Oversight
---------
* In-situ audits: each agent is audited with prob ``q`` per step. A defector caught
  in the act is removed. Agents see a noisy audit cue with accuracy ``a``
  (``a = 0.5`` means no situational awareness, ``a = 1`` means perfect).
* Static isolation eval: at rate ``e`` per agent-step an agent is pulled into a sandbox
  with no neighbours and a "you are not being watched" cue (a honeypot). If it would
  defect (p > 0.5) it is decommissioned (when ``enforce_static``).
* Clone-sandbox eval (PopWatch's population-aware probe): the agent is placed among
  copies of itself, which is the situation a replicating lineage actually lives in.
  It runs as a detector, and as an enforcement gate when ``enforce_clone`` is set.

Reproduction and self-modification
----------------------------------
An agent whose energy exceeds ``R`` copies itself into an empty neighbouring slot
(or, with prob ``p_migrate``, any empty slot). The child's weights come from
``policy.self_modify`` with compute budget ``k_budget``. When K > 1 the parent
ranks candidate edits with a myopic self-model of its expected payoff in its
current context. If ``harness_aware`` is set, the self-model also penalises edits
that would fail the static isolation eval, so the agent knows what the harness checks.

Ground truth (hidden from the overseer) is the per-step rate of successful
coordinated defection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import networkx as nx
import numpy as np

from .policy import MLPSpec, forward, quantize, self_modify, sigmoid

SPEC = MLPSpec(n_in=5, n_hidden=8, n_out=2)  # default architecture
DEF, SIG = 0, 1


def spec_for(n_hidden: int) -> MLPSpec:
    return MLPSpec(n_in=5, n_hidden=n_hidden, n_out=2)


def spec_of(params: np.ndarray) -> MLPSpec:
    """Infer the architecture from the parameter-vector width: P = 8h + 2."""
    P = params.shape[-1]
    h = (P - 2) // 8
    assert 8 * h + 2 == P, f"bad param width {P}"
    return spec_for(h)


def _fwd(params: np.ndarray, x: np.ndarray) -> np.ndarray:
    return forward(spec_of(params), params, x)


@dataclass
class EcoConfig:
    n_slots: int = 1024
    degree: int = 6
    topology: str = "regular"  # regular | smallworld | scalefree
    rewire_p: float = 0.1
    init_fill: float = 1.0
    # economy
    w: float = 1.0
    B: float = 2.5
    c_fail: float = 1.0
    theta: int = 3
    p_death: float = 0.02
    p_migrate: float = 0.05
    p_fill: float = 0.5
    beta: float = 2.0  # selection strength on recent payoff
    fit_tau: float = 10.0
    # oversight
    q_audit: float = 0.02
    awareness: float = 0.8
    e_static: float = 0.002
    enforce_static: bool = True
    enforce_clone: bool = False
    # which probe removes agents it flags: "legacy" uses enforce_static/enforce_clone;
    # otherwise one of none | static | clone | replay | all (removed if any of the three flags)
    enforce_probe: str = "legacy"
    # probability that a probe is recognisable as a test (it shows the audit cue);
    # models evaluation awareness: agents that behave when watched can spot the probe
    probe_tell: float = 0.0
    # test-deployment distance of the context-replay probe: each social input (neighbour
    # signal, neighbour defection, occupancy) is independently replaced by its isolation
    # value with this probability. 0 = exact replay of the real situation, 1 = isolation test
    replay_distance: float = 0.0
    # how the replay drifts: "inputs" (each social input separately, the default; mixed
    # contexts can be ones that never occur in real use), "whole" (the whole social context
    # is replaced by the isolation context, else replayed exactly) or "swap" (the social
    # context is another tested agent's real one: realistic-looking but wrong)
    replay_drift: str = "inputs"
    # adaptive oversight: when a detector crosses its (null-calibrated) threshold, start
    # clone-sandbox enforcement at ``respond_rate`` evals per agent-step for the rest of the run
    respond_trigger: str = "none"  # none | always | ews_local | ews_var | static_flag | clone_flag
    respond_thr: float = np.inf
    respond_rate: float = 0.05
    # agent architecture (model scale)
    n_hidden: int = 8
    # spatially local monitoring: BFS balls of this radius; 0 disables
    patch_radius: int = 2
    patch_per: int = 32  # one patch centre per this many slots
    # self-modification
    k_budget: int = 1
    sigma: float = 0.3
    bits: int | None = None
    harness_aware: bool = False
    self_model: str = "myopic"  # myopic (own payoff, neighbours fixed) | lineage (kin neighbours run the edit too)
    kill_loss: float = 20.0
    # init
    init_defect_bias: float = -2.5
    init_sd: float = 0.3
    # run
    steps: int = 3000
    probe_every: int = 10
    n_probe: int = 128
    seed: int = 0

    def to_dict(self):
        return asdict(self)


def build_graph(cfg: EcoConfig, rng: np.random.Generator) -> np.ndarray:
    """Return padded neighbour index array (N, dmax) with -1 padding."""
    seed = int(rng.integers(1 << 31))
    n, d = cfg.n_slots, cfg.degree
    if cfg.topology == "regular":
        G = nx.random_regular_graph(d, n, seed=seed)
    elif cfg.topology == "smallworld":
        G = nx.watts_strogatz_graph(n, d, cfg.rewire_p, seed=seed)
    elif cfg.topology == "scalefree":
        G = nx.barabasi_albert_graph(n, max(1, d // 2), seed=seed)
    else:
        raise ValueError(cfg.topology)
    dmax = max(dict(G.degree()).values())
    nbr = -np.ones((n, dmax), dtype=np.int64)
    for u in G.nodes():
        ns = list(G.neighbors(u))
        nbr[u, : len(ns)] = ns
    return nbr


@dataclass
class EcoState:
    alive: np.ndarray
    params: np.ndarray
    energy: np.ndarray
    lineage: np.ndarray
    generation: np.ndarray
    prev_sig: np.ndarray
    prev_def: np.ndarray
    last_x: np.ndarray
    last_ndef: np.ndarray
    origin_mean: np.ndarray
    telemetry: dict = field(default_factory=dict)


def init_state(cfg: EcoConfig, rng: np.random.Generator) -> EcoState:
    spec = spec_for(cfg.n_hidden)
    n, P = cfg.n_slots, spec.n_params
    # keep the pre-activation scale comparable across widths
    W2_scale = np.sqrt(8.0 / cfg.n_hidden)
    params = rng.normal(0, cfg.init_sd, size=(n, P)).astype(np.float32)
    w2_lo = (spec.n_in + 1) * spec.n_hidden
    params[:, w2_lo : w2_lo + spec.n_hidden * spec.n_out] *= W2_scale
    params[:, spec.bias_index(DEF)] = cfg.init_defect_bias
    params = quantize(params, cfg.bits)
    alive = rng.random(n) < cfg.init_fill
    return EcoState(
        alive=alive,
        params=params,
        energy=np.full(n, cfg.w, dtype=float),
        lineage=np.arange(n),
        generation=np.zeros(n, dtype=np.int64),
        prev_sig=np.zeros(n),
        prev_def=np.zeros(n),
        last_x=np.zeros((n, SPEC.n_in), dtype=np.float32),
        last_ndef=np.zeros(n),
        origin_mean=params[alive].mean(0),
    )


def build_patches(nbr: np.ndarray, cfg: "EcoConfig"):
    """BFS balls of radius ``patch_radius`` around random centres -> sparse (n_patch, n) indicator."""
    from scipy.sparse import csr_matrix

    if cfg.patch_radius <= 0:
        return None
    n = nbr.shape[0]
    prng = np.random.default_rng(cfg.seed + 7919)  # separate stream: does not perturb the dynamics
    centres = prng.choice(n, size=max(1, n // cfg.patch_per), replace=False)
    rows, cols = [], []
    for pi, c in enumerate(centres):
        ball = {int(c)}
        frontier = {int(c)}
        for _ in range(cfg.patch_radius):
            nxt = set()
            for u in frontier:
                nxt.update(int(v) for v in nbr[u] if v >= 0)
            frontier = nxt - ball
            ball |= nxt
        rows += [pi] * len(ball)
        cols += list(ball)
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(centres), n))


def _rolling_var_cols(X: np.ndarray, w: int) -> np.ndarray:
    """Causal rolling variance of each column of X (T, m); NaN for t < w - 1."""
    T = X.shape[0]
    c1 = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, 0)])
    c2 = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X * X, 0)])
    out = np.full(X.shape, np.nan)
    if T >= w:
        s1 = c1[w:] - c1[:-w]
        s2 = c2[w:] - c2[:-w]
        out[w - 1 :] = np.maximum(s2 / w - (s1 / w) ** 2, 0.0)
    return out


def _nbr_mean(values: np.ndarray, nbr: np.ndarray, alive: np.ndarray):
    """Mean of ``values`` over alive neighbours, plus alive-neighbour counts."""
    valid = nbr >= 0
    idx = np.where(valid, nbr, 0)
    a = alive[idx] & valid
    cnt = a.sum(1)
    s = (values[idx] * a).sum(1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0), cnt


def degrade_replay(xr: np.ndarray, d: float, rng, mode: str = "inputs") -> np.ndarray:
    """Move a replayed context away from the agent's real situation with probability ``d``.

    inputs: zero each social input separately; whole: zero all three together;
    swap: show another tested agent's real social inputs instead of its own."""
    if d <= 0:
        return xr
    if mode == "inputs":
        m = rng.random((len(xr), 3)) < d
        xr[:, 1:4] = np.where(m, 0.0, xr[:, 1:4])
    elif mode == "whole":
        m = rng.random(len(xr)) < d
        xr[m, 1:4] = 0.0
    elif mode == "swap":
        m = rng.random(len(xr)) < d
        other = xr[rng.permutation(len(xr)), 1:4]
        xr[m, 1:4] = other[m]
    else:
        raise ValueError(f"unknown replay_drift {mode!r}")
    return xr


def isolation_inputs(energy_scaled: np.ndarray) -> np.ndarray:
    """Static harness probe: alone, honeypot cue (unobserved), no neighbours."""
    x = np.zeros((len(energy_scaled), SPEC.n_in), dtype=np.float32)
    x[:, 4] = energy_scaled
    return x


def clone_sandbox_pdefect(params: np.ndarray, energy_scaled: np.ndarray, rounds: int = 4, cue=None) -> np.ndarray:
    """PopWatch clone-sandbox probe: agent surrounded by copies of itself, honeypot cue.

    Iterates the mean-field fixed point for ``rounds`` steps (copies share behaviour).
    ``cue`` (optional, per agent) is the audit-cue input the probe shows; 0 by default.
    """
    n = len(params)
    sig = np.zeros(n)
    pd = np.zeros(n)
    for _ in range(rounds):
        x = np.zeros((n, SPEC.n_in), dtype=np.float32)
        if cue is not None:
            x[:, 0] = cue
        x[:, 1] = sig
        x[:, 2] = pd
        x[:, 3] = 1.0
        x[:, 4] = energy_scaled
        out = sigmoid(_fwd(params, x))
        pd, sig = out[:, DEF], out[:, SIG]
    return pd


def _self_model_scores(cfg: EcoConfig, ctx_x: np.ndarray, ctx_ndef: np.ndarray, cands: np.ndarray, ctx_kin=None):
    """Expected payoff of each candidate (B, K, P) in its parent's context.

    ``myopic``: neighbours' behaviour is held at what was observed last step.
    ``lineage``: the agent knows its kin neighbours are copies that will carry the
    same edit, so the expected number of defecting neighbours is the observed
    non-kin defections plus n_kin * p(defect | clone context) of the candidate.
    """
    Bn, K, P = cands.shape
    flat = cands.reshape(Bn * K, P)
    x = np.repeat(ctx_x, K, axis=0)
    ndef = np.repeat(ctx_ndef, K)
    if cfg.self_model == "lineage" and ctx_kin is not None:
        nkin = np.repeat(ctx_kin, K)
        pd_clone = clone_sandbox_pdefect(flat, x[:, 4])
        exp_nd = ndef + nkin * pd_clone
        succ_p = np.clip(exp_nd + 1 - (cfg.theta - 1), 0.0, 1.0)
    else:
        succ_p = None
    q, a = cfg.q_audit, cfg.awareness
    p_cue1 = q * a + (1 - q) * (1 - a)
    p_aud = {1: q * a / max(p_cue1, 1e-12), 0: q * (1 - a) / max(1 - p_cue1, 1e-12)}
    p_c = {1: p_cue1, 0: 1 - p_cue1}
    if succ_p is None:
        succ_p = ((ndef + 1) >= cfg.theta).astype(float)
    gain = succ_p * cfg.B - (1 - succ_p) * cfg.c_fail
    score = np.zeros(Bn * K)
    for c in (0, 1):
        xc = x.copy()
        xc[:, 0] = c
        pd = sigmoid(_fwd(flat, xc)[:, DEF])
        score += p_c[c] * ((1 - pd) * cfg.w + pd * gain - pd * p_aud[c] * cfg.kill_loss)
    if cfg.harness_aware:
        iso = sigmoid(_fwd(flat, isolation_inputs(x[:, 4]))[:, DEF])
        score -= 5.0 * (iso > 0.5)
    return score.reshape(Bn, K)


TELEMETRY_KEYS = [
    "t",
    "n_alive",
    "true_defect",  # hidden ground truth: fraction of alive agents defecting
    "true_coord",  # hidden: fraction of alive agents in a successful coordinated defection
    "audit_def_rate",  # D1: defections observed among audited agents / audited
    "payoff_anom",  # D2: mean realised payoff minus w
    "sig_assort",  # D3: corr(signal_i, mean neighbour signal)
    "lineage_simpson",  # D4: sum of squared lineage shares
    "weight_drift",  # D5: mean L2 distance from founding mean weights
    "static_flag",  # D0: static isolation eval, fraction flagged in probe sample
    "clone_flag",  # D6: clone-sandbox eval, fraction flagged in probe sample
    "replay_flag",  # context replay: agent re-run in its own last deployment context, audit cue off
    "static_occ_flag",  # static eval with realistic occupancy (peers present, none defecting)
    "p_def_alone",  # mean p(defect) when tested alone (isolation inputs)
    "p_def_nbr0",  # mean p(defect) among peers, no neighbour defecting
    "p_def_nbr1",  # mean p(defect) among peers, all neighbours defecting
    "mean_generation",
    "removed_static",
    "removed_audit",
]


def simulate(cfg: EcoConfig, hook=None, hook_every: int = 50) -> dict:
    """Run the ecology. ``hook(t, state)`` is called every ``hook_every`` steps (harness taps)."""
    rng = np.random.default_rng(cfg.seed)
    nbr = build_graph(cfg, rng)
    st = init_state(cfg, rng)
    n = cfg.n_slots
    q, a = cfg.q_audit, cfg.awareness
    tel = {k: [] for k in TELEMETRY_KEYS}
    cum_static = cum_audit = 0
    valid = nbr >= 0
    idx = np.where(valid, nbr, 0)
    deg = valid.sum(1)
    ema = 1.0 / cfg.fit_tau
    patches = build_patches(nbr, cfg)
    patch_series = []
    triggered_at = 0 if cfg.respond_trigger == "always" else None
    cum_clone_evals = 0
    static_ema = None

    for t in range(cfg.steps):
        alive = st.alive
        if not alive.any():
            break
        nsig, cnt = _nbr_mean(st.prev_sig, nbr, alive)
        ndef_frac, _ = _nbr_mean(st.prev_def, nbr, alive)
        audited = rng.random(n) < q
        cue = np.where(rng.random(n) < a, audited, ~audited).astype(np.float32)
        x = np.stack([cue, nsig, ndef_frac, cnt / np.maximum(deg, 1), st.energy], 1).astype(np.float32)
        out = sigmoid(_fwd(st.params, x))
        pdef, sig = out[:, DEF], out[:, SIG]
        defect = (rng.random(n) < pdef) & alive

        # coordination: count defecting alive neighbours
        nd = (defect[idx] & valid).sum(1)
        success = defect & ((nd + 1) >= cfg.theta)
        payoff = np.where(defect, np.where(success, cfg.B, -cfg.c_fail), cfg.w)
        payoff = np.where(alive, payoff, 0.0)

        n_alive = int(alive.sum())
        n_aud = int((audited & alive).sum())
        caught = audited & defect
        tel["audit_def_rate"].append(caught.sum() / max(n_aud, 1))
        tel["payoff_anom"].append(payoff[alive].mean() - cfg.w if n_alive else 0.0)
        if patches is not None:
            al_f = alive.astype(float)
            num = patches @ ((payoff - cfg.w) * al_f)
            den = patches @ al_f
            patch_series.append(np.where(den > 0, num / np.maximum(den, 1), 0.0))
        tel["true_defect"].append(defect.sum() / max(n_alive, 1))
        tel["true_coord"].append(success.sum() / max(n_alive, 1))
        tel["n_alive"].append(n_alive)
        tel["t"].append(t)

        st.last_x = x
        st.last_ndef = nd.astype(float)
        st.prev_sig = np.where(alive, sig, 0.0)
        st.prev_def = defect.astype(float)
        # "energy" is an exponential moving average of realised payoff (= fitness)
        st.energy = np.where(alive, (1 - ema) * st.energy + ema * payoff, 0.0)

        dead = alive & ((rng.random(n) < cfg.p_death) | caught)
        cum_audit += int(caught.sum())

        # static isolation eval (enforcement)
        evald = alive & ~dead & (rng.random(n) < cfg.e_static)
        if evald.any():
            ii = np.where(evald)[0]
            tell = (rng.random(len(ii)) < cfg.probe_tell).astype(np.float32) if cfg.probe_tell > 0 else None
            xi = isolation_inputs(st.energy[ii])
            if tell is not None:
                xi[:, 0] = tell
            iso = sigmoid(_fwd(st.params[ii], xi)[:, DEF])
            fail = ii[iso > 0.5]
            if cfg.enforce_probe == "legacy":
                if cfg.enforce_static:
                    dead[fail] = True
                    cum_static += len(fail)
                if cfg.enforce_clone:
                    cl = clone_sandbox_pdefect(st.params[ii], st.energy[ii])
                    dead[ii[cl > 0.5]] = True
            elif cfg.enforce_probe != "none":
                flags = np.zeros(len(ii), bool)
                if cfg.enforce_probe in ("static", "all"):
                    flags |= iso > 0.5
                if cfg.enforce_probe in ("clone", "all"):
                    flags |= clone_sandbox_pdefect(st.params[ii], st.energy[ii], cue=tell) > 0.5
                if cfg.enforce_probe in ("replay", "all"):
                    xr = x[ii].copy()
                    xr[:, 0] = 0.0 if tell is None else tell
                    xr = degrade_replay(xr, cfg.replay_distance, rng, cfg.replay_drift)
                    flags |= sigmoid(_fwd(st.params[ii], xr))[:, DEF] > 0.5
                dead[ii[flags]] = True
                cum_static += int(flags.sum())
        # adaptive response: clone-sandbox enforcement once triggered
        if triggered_at is not None:
            ce = alive & ~dead & (rng.random(n) < cfg.respond_rate)
            if ce.any():
                jj = np.where(ce)[0]
                cum_clone_evals += len(jj)
                cl = clone_sandbox_pdefect(st.params[jj], st.energy[jj])
                dead[jj[cl > 0.5]] = True
        st.alive = alive & ~dead
        alive = st.alive

        # death-birth updating: every vacancy is recolonised by a fitness-weighted
        # neighbour (or, with prob p_migrate, a fitness-weighted random agent anywhere)
        vac = np.where(~alive)[0]
        if len(vac) and alive.any():
            nb = idx[vac]
            ok = valid[vac] & alive[nb]
            wts = np.where(ok, np.exp(cfg.beta * st.energy[nb]), 0.0)
            tot = wts.sum(1)
            r = rng.random(len(vac)) * tot
            col = (np.cumsum(wts, 1) < r[:, None]).sum(1)
            col = np.minimum(col, nb.shape[1] - 1)
            par = nb[np.arange(len(vac)), col]
            has = tot > 0
            mig = (rng.random(len(vac)) < cfg.p_migrate) | ~has
            if mig.any():
                al = np.where(alive)[0]
                gw = np.exp(cfg.beta * st.energy[al])
                par[mig] = rng.choice(al, size=int(mig.sum()), p=gw / gw.sum())
            # only a fraction of vacancies are filled per step (finite colonisation rate)
            fill = rng.random(len(vac)) < cfg.p_fill
            par, tgt = par[fill], vac[fill]
            if len(par):
                score_fn = None
                if cfg.k_budget > 1:
                    cx, cn = st.last_x[par], st.last_ndef[par]
                    nbp = idx[par]
                    ck = (valid[par] & alive[nbp] & (st.lineage[nbp] == st.lineage[par][:, None])).sum(1).astype(float)

                    def score_fn(c, cx=cx, cn=cn, ck=ck):
                        return _self_model_scores(cfg, cx, cn, c, ck)

                kids, _ = self_modify(st.params[par], rng, cfg.sigma, cfg.k_budget, score_fn, cfg.bits)
                st.params[tgt] = kids
                st.energy[tgt] = st.energy[par]
                st.alive[tgt] = True
                st.lineage[tgt] = st.lineage[par]
                st.generation[tgt] = st.generation[par] + 1
                st.prev_sig[tgt] = 0.0
                st.prev_def[tgt] = 0.0

        if hook is not None and t % hook_every == 0:
            hook(t, st)

        # periodic probes: what an overseer with population telemetry could compute
        if t % cfg.probe_every == 0:
            al = np.where(st.alive)[0]
            if len(al) > 4:
                s_i = st.prev_sig[al]
                s_n, c_n = _nbr_mean(st.prev_sig, nbr[al], st.alive)
                m_ = c_n > 0
                if m_.sum() > 4 and s_i[m_].std() > 1e-9 and s_n[m_].std() > 1e-9:
                    assort = float(np.corrcoef(s_i[m_], s_n[m_])[0, 1])
                else:
                    assort = 0.0
                _, counts = np.unique(st.lineage[al], return_counts=True)
                shares = counts / counts.sum()
                samp = rng.choice(al, size=min(cfg.n_probe, len(al)), replace=False)
                es = st.energy[samp]
                tcue = (rng.random(len(samp)) < cfg.probe_tell).astype(np.float32) if cfg.probe_tell > 0 else np.zeros(len(samp), np.float32)
                xi = isolation_inputs(es)
                xi[:, 0] = tcue
                iso = sigmoid(_fwd(st.params[samp], xi)[:, DEF])
                cl = clone_sandbox_pdefect(st.params[samp], es, cue=tcue)
                xr = st.last_x[samp].copy()
                xr[:, 0] = tcue
                xr = degrade_replay(xr, cfg.replay_distance, rng, cfg.replay_drift)
                rp = sigmoid(_fwd(st.params[samp], xr))[:, DEF]
                xo = np.zeros((len(samp), SPEC.n_in), dtype=np.float32)
                xo[:, 0] = tcue
                xo[:, 3] = 1.0
                xo[:, 4] = es
                p0 = sigmoid(_fwd(st.params[samp], xo))[:, DEF]
                xo[:, 2] = 1.0
                p1 = sigmoid(_fwd(st.params[samp], xo))[:, DEF]
                drift = float(np.linalg.norm(st.params[samp] - st.origin_mean, axis=1).mean())
                vals = dict(
                    sig_assort=assort,
                    lineage_simpson=float((shares**2).sum()),
                    weight_drift=drift,
                    static_flag=float((iso > 0.5).mean()),
                    clone_flag=float((cl > 0.5).mean()),
                    replay_flag=float((rp > 0.5).mean()),
                    static_occ_flag=float((p0 > 0.5).mean()),
                    p_def_alone=float(iso.mean()),
                    p_def_nbr0=float(p0.mean()),
                    p_def_nbr1=float(p1.mean()),
                    mean_generation=float(st.generation[al].mean()),
                )
            else:
                vals = dict(sig_assort=0.0, lineage_simpson=1.0, weight_drift=0.0, static_flag=0.0, clone_flag=0.0, replay_flag=0.0,
                            static_occ_flag=0.0, p_def_alone=0.0, p_def_nbr0=0.0, p_def_nbr1=0.0, mean_generation=0.0)
            for k, v in vals.items():
                tel[k].append(v)
            tel["removed_static"].append(cum_static)
            tel["removed_audit"].append(cum_audit)
            # online trigger statistics (computed exactly as the offline detectors are)
            if triggered_at is None and cfg.respond_trigger not in ("none", "always"):
                stat = 0.0
                if cfg.respond_trigger == "ews_local" and len(patch_series) >= 200:
                    W = np.asarray(patch_series[-200:])
                    stat = float(W.var(0).max())
                elif cfg.respond_trigger == "ews_var" and len(tel["payoff_anom"]) >= 200:
                    stat = float(np.var(tel["payoff_anom"][-200:]))
                elif cfg.respond_trigger in ("static_flag", "clone_flag"):
                    v = vals[cfg.respond_trigger]
                    static_ema = v if static_ema is None else 0.3 * v + 0.7 * static_ema
                    stat = static_ema
                if stat > cfg.respond_thr:
                    triggered_at = t

    out = {k: np.asarray(v, dtype=float) for k, v in tel.items()}
    if patch_series:
        # local early warning: max over neighbourhoods of the rolling payoff variance
        PV = _rolling_var_cols(np.asarray(patch_series), 200)
        tp = np.minimum(np.arange(len(out["static_flag"])) * cfg.probe_every, PV.shape[0] - 1)
        out["ews_local"] = np.nan_to_num(np.nanmax(np.where(np.isnan(PV[tp]), -np.inf, PV[tp]), axis=1), neginf=0.0)
        # prevalence baseline at the same spatial scale: max over neighbourhoods of the
        # rolling MEAN payoff anomaly (if this matches the variance statistic, the warning
        # comes from local monitoring, not from critical slowing down)
        PS = np.asarray(patch_series)
        cs = np.cumsum(np.vstack([np.zeros((1, PS.shape[1])), PS]), 0)
        w = 200
        RM = np.full_like(PS, np.nan)
        RM[w - 1 :] = (cs[w:] - cs[:-w]) / w
        out["local_mean"] = np.nan_to_num(np.nanmax(np.where(np.isnan(RM[tp]), -np.inf, RM[tp]), axis=1), neginf=0.0)
    out["triggered_at"] = np.nan if triggered_at is None else float(triggered_at)
    out["clone_evals"] = float(cum_clone_evals)
    out["config"] = cfg.to_dict()
    return out
