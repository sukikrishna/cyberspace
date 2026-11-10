"""Toy comparison: tree vs DAG phylogenies under directed mutation + shifting defenses."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
RNG = np.random.default_rng(7)


def fitness(traits: np.ndarray, defense_idx: int) -> float:
    """Modular niches: only dimension `defense_idx` is under pressure; need high trait there.

    Other dimensions are latent capabilities that become useful when defense rotates.
    This makes crossover valuable: merges recombine specialized modules.
    """
    return float(traits[defense_idx])


def mutate(traits: np.ndarray, defense_idx: int, step=0.08) -> np.ndarray:
    """Directed mutation: biased improvement on currently pressurized dimension."""
    out = traits.copy()
    noise = RNG.normal(0, step, size=traits.shape)
    out = out + noise
    out[defense_idx] += 0.05  # directed pressure
    return np.clip(out, 0, 1)


def run_tree(generations=80, pop=40, dim=4, defense_period=15):
    # Archive of past specialists is NOT reusable without merges (tree-only).
    pop_traits = RNG.uniform(0, 1, size=(pop, dim))
    best = []
    mean = []
    for g in range(generations):
        d_idx = (g // defense_period) % dim
        fits = np.array([fitness(t, d_idx) for t in pop_traits])
        best.append(fits.max())
        mean.append(fits.mean())
        idx = np.argsort(fits)[-(pop // 2) :]
        parents = pop_traits[idx]
        children = np.vstack([mutate(p, d_idx) for p in parents])
        pop_traits = np.vstack([parents, children])[:pop]
    return np.array(best), np.array(mean)


def run_dag(generations=80, pop=40, dim=4, defense_period=15, merge_rate=0.5):
    # Keep an explicit archive of lineages; merges recombine modules across eras.
    pop_traits = RNG.uniform(0, 1, size=(pop, dim))
    archive = [pop_traits.copy()]
    best = []
    mean = []
    merge_events = 0
    for g in range(generations):
        d_idx = (g // defense_period) % dim
        fits = np.array([fitness(t, d_idx) for t in pop_traits])
        best.append(fits.max())
        mean.append(fits.mean())
        idx = np.argsort(fits)[-(pop // 2) :]
        parents = pop_traits[idx]
        children = []
        for p in parents:
            if RNG.random() < merge_rate and archive:
                # merge current specialist with a random archived genome (horizontal transfer)
                past = archive[RNG.integers(0, len(archive))]
                q = past[RNG.integers(0, len(past))]
                child = p.copy()
                # take non-focal modules from archive, keep improving focal via mutation
                for k in range(dim):
                    if k != d_idx:
                        child[k] = q[k]
                child = mutate(child, d_idx, step=0.05)
                merge_events += 1
            else:
                child = mutate(p, d_idx)
            children.append(child)
        pop_traits = np.vstack([parents, children])[:pop]
        if g % defense_period == defense_period - 1:
            archive.append(pop_traits.copy())
    return np.array(best), np.array(mean), merge_events


def build_example_dag_figure():
    G = nx.DiGraph()
    edges = [
        ("A0", "A1"),
        ("A0", "B1"),
        ("A1", "A2"),
        ("B1", "B2"),
        ("A2", "C3"),
        ("B2", "C3"),  # merge
        ("C3", "C4"),
        ("B2", "D3"),
        ("C4", "E5"),
        ("D3", "E5"),  # second merge
    ]
    G.add_edges_from(edges)
    pos = nx.spring_layout(G, seed=2)
    plt.figure(figsize=(7, 5))
    nx.draw(
        G,
        pos,
        with_labels=True,
        node_color="#4C78A8",
        node_size=900,
        font_color="white",
        arrows=True,
        arrowsize=15,
    )
    plt.title("Agent phylogeny as DAG (merges / tool sharing)")
    plt.tight_layout()
    plt.savefig(FIG / "example_phylogeny_dag.png", dpi=150)
    plt.close()


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    n_runs = 40
    defense_period = 15
    tree_best, dag_best = [], []
    tree_recovery, dag_recovery = [], []
    for _ in range(n_runs):
        tb, _ = run_tree(defense_period=defense_period)
        db, _, _ = run_dag(defense_period=defense_period)
        tree_best.append(tb)
        dag_best.append(db)
        # Recovery: mean fitness in first 5 gens after each rotation (skip gen 0)
        for start in range(defense_period, len(tb), defense_period):
            tree_recovery.append(tb[start : start + 5].mean())
            dag_recovery.append(db[start : start + 5].mean())
    tree_best = np.vstack(tree_best)
    dag_best = np.vstack(dag_best)
    gens = np.arange(tree_best.shape[1])
    summary = pd.DataFrame(
        {
            "generation": gens,
            "tree_best_mean": tree_best.mean(0),
            "tree_best_std": tree_best.std(0),
            "dag_best_mean": dag_best.mean(0),
            "dag_best_std": dag_best.std(0),
            "dag_minus_tree": dag_best.mean(0) - tree_best.mean(0),
        }
    )
    summary.to_csv(TAB / "dag_vs_tree_fitness.csv", index=False)
    recovery = {
        "tree_post_rotation_fitness_mean": float(np.mean(tree_recovery)),
        "dag_post_rotation_fitness_mean": float(np.mean(dag_recovery)),
        "dag_recovery_advantage": float(np.mean(dag_recovery) - np.mean(tree_recovery)),
        "n_rotation_windows": len(tree_recovery),
    }
    (TAB / "dag_vs_tree_recovery.json").write_text(
        __import__("json").dumps(recovery, indent=2)
    )

    plt.figure(figsize=(9, 5))
    plt.plot(gens, summary["tree_best_mean"], label="tree (no merges)")
    plt.fill_between(
        gens,
        summary["tree_best_mean"] - summary["tree_best_std"],
        summary["tree_best_mean"] + summary["tree_best_std"],
        alpha=0.2,
    )
    plt.plot(gens, summary["dag_best_mean"], label="DAG (archive merges)")
    plt.fill_between(
        gens,
        summary["dag_best_mean"] - summary["dag_best_std"],
        summary["dag_best_mean"] + summary["dag_best_std"],
        alpha=0.2,
    )
    for x in range(defense_period, len(gens), defense_period):
        plt.axvline(x, color="gray", ls=":", alpha=0.5)
    plt.xlabel("Generation")
    plt.ylabel("Best fitness under rotating defenses")
    plt.title("Post-rotation recovery: DAG archive merges vs tree-only")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "dag_vs_tree_adaptation.png", dpi=150)
    plt.close()
    build_example_dag_figure()

    final_gap = float(summary["dag_minus_tree"].iloc[-1])
    print(f"Final mean best-fitness advantage (DAG - tree): {final_gap:.4f}")
    print(f"Mean advantage across gens: {summary['dag_minus_tree'].mean():.4f}")
    print(f"Post-rotation recovery advantage: {recovery['dag_recovery_advantage']:.4f}")


if __name__ == "__main__":
    main()
