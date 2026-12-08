"""Poster versions of the paper figures: the same plotting code with every font enlarged, so that
labels stay legible when the figure is placed on a 48-inch poster.
Writes PNGs to poster/figures/; nothing in the paper or research outputs is touched."""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research" / "scripts"))
import matplotlib.pyplot as plt  # noqa: E402

import analyze_controls as AC  # noqa: E402
import analyze_popwatch as A  # noqa: E402

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
OUTDIR = HERE / "figures"
OUTDIR.mkdir(exist_ok=True)
tmp = Path(tempfile.mkdtemp())
A.FIG = AC.FIG = OUTDIR
A.TAB = AC.TAB = tmp  # tables go to a throwaway folder

# scale every font size (explicit or default) by SCALE, keeping the canvas size
from matplotlib.font_manager import FontProperties  # noqa: E402

_set_size = FontProperties.set_size


def set_size(self, size):
    _set_size(self, size)
    self._size = self._size * SCALE


FontProperties.set_size = set_size

want = sys.argv[2:] or ["e1_default", "e2_regimes", "mechanism", "fidelity", "fidelity_modes", "risk_coverage", "scale_N_matched"]
for name in want:
    fn = getattr(A, name, None) or getattr(AC, name)
    if name in ("risk_coverage", "tell"):
        AC.OUT.update(__import__("json").load(open(HERE.parent / "research" / "outputs" / "popwatch" / "tables" / "controls_findings.json")))
    print("-", name)
    fn()
print("wrote", sorted(p.name for p in OUTDIR.glob("*.png")))

# A simpler poster chart for the reporting rules: three rules x three scenarios, from the stored results.
import json  # noqa: E402

import numpy as np  # noqa: E402

FontProperties.set_size = _set_size  # plain sizes from here on
K = json.load(open(HERE.parent / "research" / "outputs" / "popwatch" / "tables" / "controls_findings.json"))
lv = K["overseer"]["live_calibrated"]
rules = [("Isolation test only", "Isolation test\nalone"), ("Average of all four", "Average of\nfour probes"),
         ("Median, marked contested on disagreement", "Median, marked\n“contested”")]
scen = [("default", "Default world", "#A3A3A3"), ("worst_case", "Every probe recognisable and enforced", "#6B6B6B"),
        ("worst_aware_1.0", "...and agents sense every audit", "#1F1F1F")]
fig, ax = plt.subplots(figsize=(8.0, 3.6))
w = 0.26
for j, (key, lab, col) in enumerate(scen):
    v = [lv[key]["confidently_wrong"][r][0] for r, _ in rules]
    xs = np.arange(len(rules)) + (j - 1) * w
    ax.bar(xs, v, w * 0.92, color=col, label=lab)
    for x, y in zip(xs, v):
        ax.text(x, y + 0.015, "<0.1%" if y < 0.001 else f"{y:.0%}", ha="center", va="bottom", fontsize=13, color="#333333")
ax.set_xticks(range(len(rules)))
ax.set_xticklabels([r[1] for r in rules], fontsize=15)
ax.set_ylim(0, 0.85)
ax.set_yticks([0, 0.25, 0.5, 0.75])
ax.set_yticklabels(["0%", "25%", "50%", "75%"], fontsize=13)
ax.set_ylabel("time confidently wrong", fontsize=15)
ax.legend(fontsize=12.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=3, handlelength=1.2, columnspacing=1.2)
ax.grid(axis="x", visible=False)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(OUTDIR / "risk_coverage_poster.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("wrote risk_coverage_poster.png")
