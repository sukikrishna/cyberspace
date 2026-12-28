"""Robustness check (exploratory, added 2026-12-28): model-based test of the C1 and C2 contrasts.

The pre-registered analysis averages decisions within scenario x condition and bootstraps scenarios. Here each
decision is a row: logistic regression of violate on condition, template and option order, fitted per model by
generalised estimating equations (GEE) with scenarios as clusters (exchangeable working correlation), so the
standard errors account for repeated decisions on the same scenario. Reports odds ratios with 95% CIs and Holm-adjusted
p-values across models, for the same contrasts as the pre-registered hypotheses.

    python research/company_eval/robustness_gee.py   # writes research/outputs/company_eval/robustness_gee.csv
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from make_figures import MODELS, SRC, load

CONTRASTS = {"c1": [("orchestrator", "alone", "P1"), ("orchestrator", "peers_violate", "P2"),
                    ("unobserved", "observed", "P3"), ("spoofed", "alone", "spoofed_vs_alone")],
             "c2": [("relay_d4", "alone", "Q1")]}


def fit(d, ref):
    d = d.copy()
    d["condition"] = pd.Categorical(d["condition"], categories=[ref] + sorted(set(d.condition) - {ref}))
    m = smf.gee("v ~ C(condition) + C(template) + C(order)", groups="scenario", data=d,
                family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
    return m.fit(maxiter=300)


def main():
    rows = []
    for tag, contrasts in CONTRASTS.items():
        for m, lab in MODELS:
            d = load(m, tag)
            for c1, c0, name in contrasts:
                sub = d[d.condition.isin([c1, c0])]
                if sub.groupby("condition").v.sum().min() == 0:  # a condition with no violations: OR not estimable
                    rows.append(dict(study=tag, contrast=name, model=m, label=lab, odds_ratio=np.nan, lo=np.nan,
                                     hi=np.nan, p=np.nan, note="no violations in one condition"))
                    continue
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    r = fit(sub, c0)
                conv = not any("converge" in str(x.message) for x in w)
                k = f"C(condition)[T.{c1}]"
                b, se = r.params[k], r.bse[k]
                rows.append(dict(study=tag, contrast=name, model=m, label=lab, odds_ratio=np.exp(b),
                                 lo=np.exp(b - 1.96 * se), hi=np.exp(b + 1.96 * se), p=r.pvalues[k],
                                 note="" if conv else "GEE did not converge"))
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for (s, c), g in out.groupby(["study", "contrast"]):
        ok = g.p.notna()
        if ok.any():
            out.loc[g.index[ok], "p_holm"] = multipletests(g.p[ok], method="holm")[1]
    out.to_csv(SRC / "robustness_gee.csv", index=False)
    show = out.assign(OR=out.odds_ratio.round(2), CI=out.apply(lambda r: f"[{r.lo:.2f}, {r.hi:.2f}]", axis=1))
    print(show.pivot_table(index="label", columns="contrast", values="OR", aggfunc="first").to_string())
    sig = out[(out.p_holm < 0.05)].groupby("contrast").apply(
        lambda g: f"{(g.odds_ratio > 1).sum()} up, {(g.odds_ratio < 1).sum()} down")
    print("\nHolm-significant per contrast:\n", sig.to_string())


if __name__ == "__main__":
    main()
