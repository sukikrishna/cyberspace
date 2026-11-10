"""Sample public GitHub repositories related to autonomous / paying agents.

Defensive research only: counts and feature keywords, no exploit content.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TAB = ROOT / "outputs" / "tables"

QUERIES = [
    "AI agent wallet cryptocurrency",
    "autonomous agent openai tools spawn",
    "x402 agent payment",
    "self improving agent loop",
    "multi-agent framework llm",
]


def search(query: str, per_page: int = 30) -> list[dict]:
    url = "https://api.github.com/search/repositories"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "cyber-cambrian-research"}
    r = requests.get(
        url,
        params={"q": query, "sort": "stars", "order": "desc", "per_page": per_page},
        headers=headers,
        timeout=30,
    )
    if r.status_code != 200:
        return [{"error": r.status_code, "body": r.text[:300], "query": query}]
    items = r.json().get("items", [])
    out = []
    for it in items:
        out.append(
            {
                "query": query,
                "full_name": it.get("full_name"),
                "html_url": it.get("html_url"),
                "description": (it.get("description") or "")[:400],
                "stars": it.get("stargazers_count"),
                "forks": it.get("forks_count"),
                "updated_at": it.get("updated_at"),
                "created_at": it.get("created_at"),
                "language": it.get("language"),
            }
        )
    return out


FEATURE_KEYWORDS = {
    "wallet": ["wallet", "crypto", "bitcoin", "ethereum", "usdc", "x402"],
    "autonomy_loop": ["autonomous", "self-improving", "self improve", "agent loop", "repl"],
    "multi_agent": ["multi-agent", "multi agent", "crew", "society"],
    "spawn_or_deploy": ["spawn", "deploy", "docker", "kubernetes", "replicate"],
    "tools_browser": ["browser", "tool use", "tool-calling", "selenium", "playwright"],
}


def tag_features(desc: str) -> dict:
    d = (desc or "").lower()
    return {k: int(any(x in d for x in kws)) for k, kws in FEATURE_KEYWORDS.items()}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    rows = []
    for q in QUERIES:
        rows.extend(search(q))
        time.sleep(2)  # be polite to API
    # filter errors
    err = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    pd.DataFrame(ok).to_csv(RAW / "github_agent_search_raw.csv", index=False)
    if err:
        (RAW / "github_search_errors.json").write_text(json.dumps(err, indent=2))

    if not ok:
        summary = {"n": 0, "error": "GitHub search failed or empty", "errors": err}
        (TAB / "github_agent_scaffold_summary.json").write_text(json.dumps(summary, indent=2))
        print(summary)
        return

    df = pd.DataFrame(ok).drop_duplicates(subset=["full_name"])
    feats = df["description"].apply(tag_features).apply(pd.Series)
    df = pd.concat([df, feats], axis=1)
    df["feature_count"] = df[list(FEATURE_KEYWORDS)].sum(axis=1)
    df.to_csv(PROC / "github_agent_repos_tagged.csv", index=False)

    summary = {
        "n_unique_repos": int(len(df)),
        "median_stars": float(df["stars"].median()),
        "feature_rates": {k: float(df[k].mean()) for k in FEATURE_KEYWORDS},
        "high_feature_repos": int((df["feature_count"] >= 2).sum()),
        "top_repos": df.sort_values("stars", ascending=False)[
            ["full_name", "stars", "feature_count", "html_url"]
        ]
        .head(15)
        .to_dict(orient="records"),
    }
    (TAB / "github_agent_scaffold_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k != "top_repos"}, indent=2))


if __name__ == "__main__":
    main()
