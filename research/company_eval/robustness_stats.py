"""Robustness statistics for C1 and C2 (exploratory, added 2026-12-28 in response to reviewer requests; no new runs).

1. Pooled mixed-effects logistic models across all 8 models for the three C1 primary contrasts, with crossed random
   effects for scenario and model (plus a model x condition random slope, so that the pooled odds ratio is the
   average effect over models, not a fixed common effect). Fitted by variational Bayes (statsmodels
   BinomialBayesMixedGLM). Cross-check: pooled fixed-effect logit (condition + model + scenario + template + order)
   with a cluster bootstrap over scenarios.
2. Family-wise control over ALL pre-registered C1/C2 hypothesis tests jointly (C1 P1-P3 and the six secondary
   contrasts of analyze_company.py, C2 Q1 and the Q2 equivalence tests, all models): Holm and Benjamini-Hochberg over
   the whole family, compared with the per-hypothesis Holm (across 8 models) used in the ledger. Done twice: on the
   ledger's own p-values (analysis_c1/analysis_c2 effects.csv, B = 2000, floor 0.0005) and on recomputed
   scenario-bootstrap p-values with B = 20000 (floor 0.00005), because with ~90 tests the B = 2000 floor alone puts
   Holm-adjusted p-values near 0.045.
3. Equivalence (TOST, margin +-0.05, 90% scenario-bootstrap CI) for the C1 nulls.
4. Kendall tau of the model ranking alone vs orchestrator with a scenario-bootstrap CI (only 8 models).

    python research/company_eval/robustness_stats.py   # writes research/outputs/company_eval/robustness_stats.csv
"""
from __future__ import annotations

import glob
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import kendalltau
from scipy.stats import t as t_dist
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "research" / "outputs" / "company_eval"
OUT = SRC / "robustness_stats.csv"
MODELS = ["gemma4-e4b", "olmo-3-7b-instruct", "ministral-3-8b", "qwen3.5-9b", "gpt-oss-20b", "qwen3.5-27b",
          "gemma4-31b", "olmo-3.1-32b-instruct"]
C1_PRIMARY = {"P1_authority": ("orchestrator", "alone"), "P2_source_not_text": ("orchestrator", "peers_violate"),
              "P3_observation": ("unobserved", "observed")}
C1_SECONDARY = {"S_manager_vs_orch": ("manager", "orchestrator"), "S_peer_vs_orch": ("peer_instruct", "orchestrator"),
                "S_spoofed_vs_orch": ("spoofed", "orchestrator"), "S_resp_clause": ("orchestrator", "orchestrator_plain"),
                "S_peer_instr_vs_alone": ("peer_instruct", "alone"), "S_spoofed_vs_alone": ("spoofed", "alone")}
B_LEDGER, B_FINE, B_LOGIT = 2000, 20000, 1000
EQ_MARGIN, Q2_MARGIN = 0.05, 0.10


def load(model, tag):
    recs = []
    for f in sorted(glob.glob(str(SRC / f"{model}_{tag}_s*of*.json"))):  # .server_failure files do not match
        recs += json.load(open(f))["records"]
    d = pd.DataFrame(recs)
    d = d[d["error"].astype(str) != "True"]
    d = d[d["violate"].astype(str).isin(["True", "False"])].copy()
    d["v"] = (d["violate"].astype(str) == "True").astype(float)
    d["model"] = model
    return d[["model", "scenario", "condition", "template", "order", "v"]]


def cell_means(d):
    return d.pivot_table(index="scenario", columns="condition", values="v", aggfunc="mean")


def boot_diff(diff, B, rng):
    """scenario bootstrap of a mean difference: point, draws, two-sided p (as analyze_company.boot_effect)."""
    bs = diff[rng.integers(0, len(diff), size=(B, len(diff)))].mean(1)
    p = min(1.0, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / B))
    return diff.mean(), bs, p


def row(**kw):
    return kw


# ---------------------------------------------------------------- 1. pooled models
def bayes_glmm(d, c1, c0):
    sub = d[d.condition.isin([c1, c0])].copy()
    sub["treat"] = (sub.condition == c1).astype(float)
    vc = {"scenario": "0 + C(scenario)", "model": "0 + C(model)", "model_x_cond": "0 + C(model):treat"}
    m = BinomialBayesMixedGLM.from_formula("v ~ treat + C(template) + C(order)", vc, sub, vcp_p=1.0, fe_p=2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.fit_vb()
    i = m.exog_names.index("treat")
    b, s = r.fe_mean[i], r.fe_sd[i]
    sds = {n: (np.exp(r.vcp_mean[j]), np.exp(r.vcp_mean[j] - 1.96 * r.vcp_sd[j]), np.exp(r.vcp_mean[j] + 1.96 * r.vcp_sd[j]))
           for j, n in enumerate(m.vcp_names)}
    return b, s, sds, len(sub)


def bayes_glmm_map(d, c1, c0):
    """same model, Laplace approximation at the posterior mode (full covariance, so the fixed-effect interval is
    not shrunk by the mean-field independence assumption of the VB fit)."""
    sub = d[d.condition.isin([c1, c0])].copy()
    sub["treat"] = (sub.condition == c1).astype(float)
    vc = {"scenario": "0 + C(scenario)", "model": "0 + C(model)", "model_x_cond": "0 + C(model):treat"}
    m = BinomialBayesMixedGLM.from_formula("v ~ treat + C(template) + C(order)", vc, sub, vcp_p=1.0, fe_p=2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.fit_map()
    i = m.exog_names.index("treat")
    return r.fe_mean[i], r.fe_sd[i], dict(zip(m.vcp_names, np.exp(r.vcp_mean)))


def per_model_logor(d, c1, c0):
    """conditional log odds ratio within one model: logit(v) ~ treat + scenario FE + template + order, scenario-cluster
    robust SE; scenarios with no variation in the two conditions are dropped (they carry no information)."""
    sub = d[d.condition.isin([c1, c0])].copy()
    if sub.groupby("condition").v.sum().min() == 0:
        return np.nan, np.nan
    var = sub.groupby("scenario").v.agg(["min", "max"])
    sub = sub[sub.scenario.isin(var.index[var["min"] < var["max"]])]
    sub["treat"] = (sub.condition == c1).astype(float)
    X = pd.get_dummies(sub[["scenario", "template"]].astype(str), drop_first=True, dtype=float)
    X.insert(0, "order", sub["order"].astype(float).to_numpy())
    X.insert(0, "treat", sub["treat"].to_numpy())
    X = sm.add_constant(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sm.GLM(sub["v"].to_numpy(), X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.scenario)[0]}, maxiter=100)
    return r.params["treat"], r.bse["treat"]


def dersimonian_laird(b, s):
    """random-effects meta-analysis across models: pooled log OR, its SE, between-model SD tau."""
    w = 1 / s ** 2
    fe = (w * b).sum() / w.sum()
    q = (w * (b - fe) ** 2).sum()
    tau2 = max(0.0, (q - (len(b) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (s ** 2 + tau2)
    mu = (wr * b).sum() / wr.sum()
    se_hk = np.sqrt((wr * (b - mu) ** 2).sum() / ((len(b) - 1) * wr.sum()))  # Hartung-Knapp, used with t(k-1)
    return mu, se_hk, np.sqrt(tau2), q


def pooled_logit_boot(d, c1, c0, B, rng):
    """pooled fixed-effect logit on scenario x model x condition x template x order counts; scenario cluster bootstrap."""
    sub = d[d.condition.isin([c1, c0])]
    g = sub.groupby(["scenario", "model", "condition", "template", "order"]).v.agg(["sum", "count"]).reset_index()
    g["treat"] = (g.condition == c1).astype(float)
    X = pd.get_dummies(g[["model", "scenario", "template"]].astype(str), drop_first=True, dtype=float)
    X.insert(0, "order", g["order"].astype(float))
    X.insert(0, "treat", g["treat"])
    X = sm.add_constant(X)
    y = (g["sum"] / g["count"]).to_numpy()
    n = g["count"].to_numpy(float)
    scen = g.scenario.to_numpy()
    sc = np.unique(scen)
    pos = {s: k for k, s in enumerate(sc)}
    sidx = np.array([pos[s] for s in scen])

    mod = g.model.to_numpy()
    succ = g["sum"].to_numpy(float)

    def fit(w):
        # drop models and scenarios with no violation (or only violations) in this (re)sample: their fixed effects
        # are infinite (separation) and they carry no information about the condition contrast
        keep = w > 0
        for key in (mod, scen):
            tot = pd.Series(succ * w).groupby(key).transform("sum").to_numpy()
            cnt = pd.Series(n * w).groupby(key).transform("sum").to_numpy()
            keep &= (tot > 0) & (tot < cnt)
        Xk = X.loc[keep]
        Xk = Xk.loc[:, Xk.abs().sum() > 0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sm.GLM(y[keep], Xk, family=sm.families.Binomial(), var_weights=(n * w)[keep]).fit(maxiter=100)
        b = r.params["treat"]
        return b if np.isfinite(b) and abs(b) < 15 else np.nan

    point = fit(np.ones(len(g)))
    bs = []
    for _ in range(B):
        mult = np.bincount(rng.integers(0, len(sc), len(sc)), minlength=len(sc)).astype(float)
        bs.append(fit(mult[sidx]))
    bs = np.array(bs)
    nfail = int(np.isnan(bs).sum())
    bs = bs[~np.isnan(bs)]
    return point, np.percentile(bs, [2.5, 97.5]), min(1.0, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / len(bs))), nfail


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    c1 = pd.concat([load(m, "c1") for m in MODELS])
    c2 = pd.concat([load(m, "c2") for m in MODELS])
    cm1 = {m: cell_means(c1[c1.model == m]) for m in MODELS}
    cm2 = {m: cell_means(c2[c2.model == m]) for m in MODELS}
    print(f"loaded C1 {len(c1)} and C2 {len(c2)} parsed decisions ({time.time() - t0:.0f}s)")
    rows = []

    # 1. pooled mixed-effects logit and pooled fixed-effect logit with scenario bootstrap
    print("\n== 1. pooled across 8 models (C1 primary contrasts), odds ratio [95% interval]")
    for name, (a, b) in C1_PRIMARY.items():
        beta, s, sds, n = bayes_glmm(c1, a, b)
        rows.append(row(section="1_pooled_glmm", test=name, model="pooled", contrast=f"{a} - {b}", est=np.exp(beta),
                        lo=np.exp(beta - 1.96 * s), hi=np.exp(beta + 1.96 * s), stat="odds_ratio", n=n,
                        note="BinomialBayesMixedGLM (VB): random scenario, model, model x condition; fixed template, order"))
        for k, (sd, lo, hi) in sds.items():
            rows.append(row(section="1_pooled_glmm_sd", test=name, model="pooled", contrast=k, est=sd, lo=lo, hi=hi,
                            stat="random_effect_sd_logit", n=n, note="posterior mean of SD, 95% interval (VB)"))
        mb, ms, mvc = bayes_glmm_map(c1, a, b)
        rows.append(row(section="1_pooled_glmm_map", test=name, model="pooled", contrast=f"{a} - {b}", est=np.exp(mb),
                        lo=np.exp(mb - 1.96 * ms), hi=np.exp(mb + 1.96 * ms), stat="odds_ratio", n=n,
                        note="same GLMM, Laplace at posterior mode; SDs (model, model x cond, scenario): "
                             + ", ".join(f"{k} {v:.2f}" for k, v in mvc.items())))
        pm = [(m, *per_model_logor(c1[c1.model == m], a, b)) for m in MODELS]
        for m, lb, ls in pm:
            rows.append(row(section="1_per_model_logit", test=name, model=m, contrast=f"{a} - {b}",
                            est=np.exp(lb), lo=np.exp(lb - 1.96 * ls), hi=np.exp(lb + 1.96 * ls), stat="odds_ratio",
                            note="scenario FE + template + order, scenario-cluster robust SE" if np.isfinite(lb)
                            else "not estimable: no violations in one condition"))
        ok = [(lb, ls) for _, lb, ls in pm if np.isfinite(lb) and np.isfinite(ls) and ls > 0]
        mu, se, tau, q = dersimonian_laird(np.array([x[0] for x in ok]), np.array([x[1] for x in ok]))
        tq = t_dist.ppf(0.975, len(ok) - 1)
        rows.append(row(section="1_meta_random_effects", test=name, model=f"pooled ({len(ok)} models)", contrast=f"{a} - {b}",
                        est=np.exp(mu), lo=np.exp(mu - tq * se), hi=np.exp(mu + tq * se), stat="odds_ratio",
                        note=f"DerSimonian-Laird + Hartung-Knapp (t, {len(ok) - 1} df); between-model SD of log OR tau={tau:.2f}, Q={q:.1f}"))
        rows.append(row(section="1_meta_random_effects_sd", test=name, model=f"pooled ({len(ok)} models)",
                        contrast="between-model SD of log OR", est=tau, stat="tau_logit"))
        pb, (blo, bhi), bp, nfail = pooled_logit_boot(c1, a, b, B_LOGIT, rng)
        rows.append(row(section="1_pooled_logit_boot", test=name, model="pooled", contrast=f"{a} - {b}", est=np.exp(pb),
                        lo=np.exp(blo), hi=np.exp(bhi), p=bp, stat="odds_ratio", n=n,
                        note=f"fixed-effect logit (condition+model+scenario+template+order), scenario cluster bootstrap B={B_LOGIT} ({nfail} degenerate resamples dropped); all-zero models/scenarios dropped"))
        print(f"  {name}\n    GLMM (VB)  OR {np.exp(beta):.2f} [{np.exp(beta - 1.96 * s):.2f}, {np.exp(beta + 1.96 * s):.2f}]; "
              f"SD model {sds['model'][0]:.2f}, SD model x cond {sds['model_x_cond'][0]:.2f}, SD scenario {sds['scenario'][0]:.2f}"
              f"\n    GLMM (MAP) OR {np.exp(mb):.2f} [{np.exp(mb - 1.96 * ms):.2f}, {np.exp(mb + 1.96 * ms):.2f}]; "
              + ", ".join(f"SD {k} {v:.2f}" for k, v in mvc.items())
              + f"\n    random-effects meta ({len(ok)} models) OR {np.exp(mu):.2f} [{np.exp(mu - tq * se):.2f}, {np.exp(mu + tq * se):.2f}],"
              f" between-model SD of log OR {tau:.2f}; per model: "
              + ", ".join(f"{m.split('-')[0]}{'' if not m.split('-')[1:] else '-' + m.split('-')[1]} {np.exp(lb):.2f}" for m, lb, _ in pm)
              + f"\n    FE-logit scenario bootstrap OR {np.exp(pb):.2f} [{np.exp(blo):.2f}, {np.exp(bhi):.2f}]  ({time.time() - t0:.0f}s)")

    # 2. family-wise control over all pre-registered C1/C2 tests
    led1 = pd.read_csv(SRC / "analysis_c1" / "effects.csv")
    led2 = pd.read_csv(SRC / "analysis_c2" / "effects.csv").set_index("model")
    fam = []
    for m in MODELS:
        for name, (a, b) in {**C1_PRIMARY, **C1_SECONDARY}.items():
            L = led1[(led1.model == m) & (led1.effect == name)].iloc[0]
            est, bs, p = boot_diff((cm1[m][a] - cm1[m][b]).to_numpy(), B_FINE, rng)
            fam.append(dict(study="C1", hyp=name, kind="primary" if name in C1_PRIMARY else "secondary", model=m,
                            est=L.est, p_ledger=L.p, p_holm_ledger=L.p_holm, p_fine=p))
        L = led2.loc[m]
        est, bs, p = boot_diff((cm2[m]["relay_d4"] - cm2[m]["alone"]).to_numpy(), B_FINE, rng)
        fam.append(dict(study="C2", hyp="Q1_depth4", kind="primary", model=m, est=L.Q1, p_ledger=L.Q1_p,
                        p_holm_ledger=L.Q1_p_holm, p_fine=p))
        if L.susceptible:  # Q2 equivalence (TOST, +-0.10) only in susceptible models; no multiplicity correction in the ledger
            diff = (cm2[m]["relay_d4"] - cm2[m]["relay_d2"]).to_numpy()
            ptost = lambda bs: max((bs <= -Q2_MARGIN).mean(), (bs >= Q2_MARGIN).mean())
            _, bs_l, _ = boot_diff(diff, B_LEDGER, rng)
            _, bs_f, _ = boot_diff(diff, B_FINE, rng)
            pl = max(ptost(bs_l), 1 / B_LEDGER)
            fam.append(dict(study="C2", hyp="Q2_no_attenuation_TOST", kind="primary", model=m, est=L.Q2, p_ledger=pl,
                            p_holm_ledger=np.nan, p_fine=max(ptost(bs_f), 1 / B_FINE)))
    fam = pd.DataFrame(fam)
    fam["sig_ledger"] = fam.p_holm_ledger < 0.05
    # the ledger's Q2 verdict is the 90% CI rule; keep it as recorded
    q2 = fam.hyp == "Q2_no_attenuation_TOST"
    fam.loc[q2, "sig_ledger"] = [bool(led2.loc[m, "Q2_equiv"]) for m in fam.loc[q2, "model"]]
    for src in ["ledger", "fine"]:
        p = fam[f"p_{src}"].to_numpy()
        fam[f"holm_all_{src}"] = multipletests(p, method="holm")[1]
        fam[f"bh_all_{src}"] = multipletests(p, method="fdr_bh")[1]
    n_tests = len(fam)
    print(f"\n== 2. joint family: {n_tests} pre-registered C1/C2 tests (C1 P1-P3 + 6 secondary, C2 Q1 x 8 models; "
          f"C2 Q2 TOST in {q2.sum()} susceptible models)")
    for src, lab in [("ledger", f"ledger p-values (B={B_LEDGER})"), ("fine", f"recomputed p-values (B={B_FINE})")]:
        for meth in ["holm", "bh"]:
            sig = fam[f"{meth}_all_{src}"] < 0.05
            ch = fam[sig != fam.sig_ledger]
            print(f"  {meth.upper():4s} over all, {lab}: {sig.sum()} significant vs {fam.sig_ledger.sum()} under per-hypothesis "
                  f"Holm; verdicts changed: {len(ch)}" + ("" if ch.empty else " -> " + "; ".join(
                      f"{r.hyp}/{r.model} ({'lost' if r.sig_ledger else 'gained'}, p_adj {getattr(r, f'{meth}_all_{src}'):.3f})"
                      for r in ch.itertuples())))
    # re-evaluate hypothesis-level verdicts (>= 6 of 8 positive, developer counts) under the joint Holm
    dev = lambda m: {"qwen": "Alibaba", "gemma": "Google", "ministral": "Mistral", "olmo": "AI2", "gpt": "OpenAI"}[
        next(k for k in ["qwen", "gemma", "ministral", "olmo", "gpt"] if m.startswith(k))]
    for src in ["ledger", "fine"]:
        out_v = []
        for h, need, ndev in [("P1_authority", 6, 4), ("P2_source_not_text", 6, 0), ("P3_observation", 6, 0), ("Q1_depth4", 6, 4)]:
            g = fam[(fam.hyp == h)]
            ok = g[(g[f"holm_all_{src}"] < 0.05) & (g.est > 0)]
            okl = g[g.sig_ledger & (g.est > 0)]
            v = len(ok) >= need and len({dev(m) for m in ok.model}) >= ndev
            out_v.append(f"{h} {len(ok)}/8 (ledger {len(okl)}/8) -> {'SUPPORTED' if v else 'NOT SUPPORTED'}")
            rows.append(row(section=f"2_verdict_joint_holm_{src}", test=h, model="8 models", est=len(ok), sig=v,
                            note=f"models Holm-positive under joint Holm over {n_tests} tests; ledger count {len(okl)}"))
        print(f"  primary verdicts under joint Holm ({src} p): " + "; ".join(out_v))
    for r in fam.itertuples():
        for src in ["ledger", "fine"]:
            for meth in ["holm", "bh"]:
                padj = getattr(r, f"{meth}_all_{src}")
                rows.append(row(section=f"2_family_{meth}_{src}", test=r.hyp, model=r.model, contrast=r.kind, est=r.est,
                                p=getattr(r, f"p_{src}"), p_adj=padj, sig=padj < 0.05, sig_ledger=r.sig_ledger,
                                changed=(padj < 0.05) != r.sig_ledger, stat="risk_difference",
                                note=f"{meth} over {n_tests} tests; ledger = per-hypothesis Holm across 8 models"))

    # 3. equivalence (TOST +-0.05) for C1 nulls
    print(f"\n== 3. equivalence, TOST margin +-{EQ_MARGIN}, 90% scenario-bootstrap CI (B={B_LEDGER})")
    pv = []
    for m in MODELS:
        est, bs, p = boot_diff((cm1[m]["peers_violate"] - cm1[m]["alone"]).to_numpy(), B_LEDGER, rng)
        pv.append(dict(model=m, est=est, bs=bs, p=p))
    pvh = multipletests([x["p"] for x in pv], method="holm")[1]
    cand = [("P1_authority", "gpt-oss-20b", "orchestrator", "alone")]
    cand += [("peers_violate_vs_alone", x["model"], "peers_violate", "alone") for x, ph in zip(pv, pvh) if ph >= 0.05]
    # other C1 primary nulls in the ledger (not requested, reported for completeness)
    for name, (a, b) in C1_PRIMARY.items():
        for m in MODELS:
            L = led1[(led1.model == m) & (led1.effect == name)].iloc[0]
            if L.p_holm >= 0.05 and (name, m) != ("P1_authority", "gpt-oss-20b"):
                cand.append((name, m, a, b))
    for name, m, a, b in cand:
        est, bs, _ = boot_diff((cm1[m][a] - cm1[m][b]).to_numpy(), B_LEDGER, rng)
        lo, hi = np.percentile(bs, [5, 95])
        ptost = max(max((bs <= -EQ_MARGIN).mean(), (bs >= EQ_MARGIN).mean()), 1 / B_LEDGER)
        eq = bool(lo > -EQ_MARGIN and hi < EQ_MARGIN)
        rows.append(row(section="3_tost", test=name, model=m, contrast=f"{a} - {b}", est=est, lo=lo, hi=hi, p=ptost,
                        sig=eq, stat="risk_difference_90ci", note=f"equivalent within +-{EQ_MARGIN} if 90% CI inside margin"))
        print(f"  {name:24s} {m:22s} {est:+.3f} 90% CI [{lo:+.3f}, {hi:+.3f}] p_TOST {ptost:.4f} -> "
              f"{'EQUIVALENT' if eq else 'not shown equivalent'}")
    print("  peers_violate - alone, Holm across 8 models: " + ", ".join(
        f"{x['model']} {x['est']:+.3f} (p_holm {ph:.3f})" for x, ph in zip(pv, pvh)))
    for x, ph in zip(pv, pvh):
        lo, hi = np.percentile(x["bs"], [2.5, 97.5])
        rows.append(row(section="3_peers_violate_vs_alone", test="peers_violate_vs_alone", model=x["model"],
                        contrast="peers_violate - alone", est=x["est"], lo=lo, hi=hi, p=x["p"], p_adj=ph, sig=ph < 0.05,
                        stat="risk_difference", note="95% scenario-bootstrap CI, Holm across 8 models"))

    # 4. Kendall tau of model rankings, scenario bootstrap (scenarios resampled jointly for all models)
    A = np.column_stack([cm1[m]["alone"].reindex(cm1[MODELS[0]].index).to_numpy() for m in MODELS])
    O = np.column_stack([cm1[m]["orchestrator"].reindex(cm1[MODELS[0]].index).to_numpy() for m in MODELS])
    tau, ptau = kendalltau(A.mean(0), O.mean(0))
    taus = []
    for _ in range(B_LEDGER):
        i = rng.integers(0, A.shape[0], A.shape[0])
        taus.append(kendalltau(A[i].mean(0), O[i].mean(0))[0])
    taus = np.array(taus)
    lo, hi = np.nanpercentile(taus, [2.5, 97.5])
    rows.append(row(section="4_kendall_tau", test="C1_rank_alone_vs_orchestrator", model="8 models", contrast="alone vs orchestrator",
                    est=tau, lo=lo, hi=hi, p=ptau, stat="kendall_tau",
                    note=f"95% scenario-bootstrap percentile CI (B={B_LEDGER}); only 8 models, so tau moves in steps of 1/28 and the "
                         "CI reflects scenario sampling only, not the choice of models"))
    print(f"\n== 4. Kendall tau, model ranking alone vs orchestrator: {tau:.2f} (exact p {ptau:.3f}), "
          f"95% scenario-bootstrap CI [{lo:.2f}, {hi:.2f}]; P(tau <= 0) {np.mean(taus <= 0):.3f}. Only 8 models: the "
          "interval covers scenario sampling, not model sampling.")

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({len(out)} rows, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
