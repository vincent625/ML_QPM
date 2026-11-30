"""Regenerate docs/assets/low_read_walkthrough.png from the repository root:

    python docs/figures/render_low_read_walkthrough.py

Every input is invented here; no original plugin image or fleet data is displayed.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from qpm_background_calibration import excess_score
from qpm_weighted_deviation import weighted_deviation

PAPER, INK, MUTED = "#FBFCFA", "#193840", "#4D6266"
TEAL, BLUE, ORANGE, BAND = "#10786E", "#0072B2", "#BA4C15", "#CDE6DE"


def draw():
    t = np.linspace(0.0, 1.0, 32)
    # One synthetic waveform per illustrative prior good run. A fixed shape
    # and symmetric magnitudes give a deterministic median. All inputs are
    # baseline-centred exactly as for the score: median of the first 3 points.
    profile = np.interp(t, [0, .12, .31, .66, .81, 1], [0, 0, 62, 105, 109, 76])
    scales = np.linspace(.84, 1.16, 20)
    wave_peers = np.outer(scales, profile)
    target_wave = profile * 1.035
    q05, median, q95 = np.quantile(wave_peers, [.05, .5, .95], axis=0)
    def dist(wave):
        return weighted_deviation(wave, median)["waveform_deviation_score"]
    score = dist(target_wave)
    excess = excess_score(score, [dist(w) for w in wave_peers])["historical_excess_e"]
    assert score < 1 and excess < 1
    assert np.all((target_wave >= q05 - 1e-10) & (target_wave <= q95 + 1e-10))

    # A single invented entropy-spread value per synthetic good run.
    entropy = np.array([.391, .397, .401, .406, .409, .412, .414, .415, .418, .419,
                        .421, .423, .426, .427, .431, .433, .435, .438, .443, .449])
    target_entropy = .360
    lo, center, hi = np.quantile(entropy, [.05, .5, .95])
    assert target_entropy < lo and len(entropy) == len(wave_peers)

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":INK,
                         "axes.labelcolor":INK, "xtick.color":MUTED, "ytick.color":MUTED,
                         "axes.edgecolor":"#A7B9B9", "axes.linewidth":.8,
                         "pdf.fonttype":42, "ps.fonttype":42})
    fig = plt.figure(figsize=(11.5, 5.25), facecolor=PAPER)
    fig.text(.045, .94, "QPM SENTINEL   /   SYNTHETIC CASE", fontsize=9.5,
             color=TEAL, weight="bold", va="center")
    fig.text(.045, .845, "A low-read run, two evidence checks", fontsize=24, weight="bold")
    fig.text(.047, .775, "18M reads vs. a 25M single-lane GX8 minimum   ·   20 invented prior good runs",
             fontsize=12.3, color=MUTED)
    fig.text(.05, .674, "a   QPM: one matched dispense", weight="bold", fontsize=15)
    fig.text(.545, .674, "b   CSA: RawTrace image-entropy spread", weight="bold", fontsize=15)
    fig.add_artist(Line2D([.504,.504],[.18,.71], transform=fig.transFigure, color="#D5DEDC", lw=1))

    grid = fig.add_gridspec(1, 2, left=.095, right=.95, top=.61, bottom=.365,
                            width_ratios=[1,1.03], wspace=.45)
    ax = fig.add_subplot(grid[0]); ax.set_facecolor(PAPER)
    ax.fill_between(t*100, q05, q95, color=BAND, label="Prior 5th–95th")
    ax.plot(t*100, target_wave, color=BLUE, lw=2.9, label="Target")
    ax.plot(t*100, median, color=INK, lw=1.6, ls=(0,(4,3)), label="Prior median")
    ax.set(xlim=(0,100), ylim=(-5,132), xticks=[0,50,100], yticks=[0,50,100],
           xlabel="Operation progress (%)", ylabel="QPM counts")
    ax.grid(axis="y", color="#DFE7E4", lw=.7)
    ax.set_axisbelow(True); ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(labelsize=10)
    ax.legend(handles=[Line2D([],[],lw=2.9,color=BLUE,label="Target"),
                       Line2D([],[],lw=1.6,color=INK,ls=(0,(4,3)),label="Median"),
                       Patch(facecolor=BAND,label="5th–95th")],
              loc="upper left", fontsize=8.7, frameon=False, ncol=3, handlelength=1.6,
              handletextpad=.4, columnspacing=.9, borderaxespad=0)

    bx = fig.add_subplot(grid[1]); bx.set_facecolor(PAPER)
    bx.set(xlim=(.347,.457),ylim=(0,1),xticks=[.36,.39,.42,.45],yticks=[],
           xlabel="Image-entropy spread (bits)")
    bx.spines[["top","right","left"]].set_visible(False); bx.tick_params(labelsize=10)
    bx.axhline(.49, color="#D8E1DF", lw=1, zorder=1)
    bx.add_patch(Rectangle((lo,.36),hi-lo,.26,facecolor=BAND,edgecolor=TEAL,linewidth=.9))
    bx.plot([center,center],[.34,.64],color=TEAL,lw=2, zorder=2)
    # Alternate marker heights so each small dot remains visible.
    y = .48 + np.tile([-.045,.045], len(entropy)//2)
    bx.scatter(entropy, y, s=16, color=TEAL, edgecolor=PAPER, linewidth=.4, zorder=3)
    bx.scatter([target_entropy],[.49],marker="D",s=82,color=ORANGE,edgecolor=PAPER,lw=1, zorder=5)
    bx.text(target_entropy,.70,f"Target\n{target_entropy:.3f}",ha="center",va="bottom",
            fontsize=10.5,weight="bold",color=ORANGE,linespacing=1.15)
    bx.text((lo+hi)/2,.70,f"Prior 5th–95th\n{lo:.3f}–{hi:.3f}",ha="center",
            va="bottom",fontsize=10.5,weight="bold",color=TEAL,linespacing=1.15)

    fig.text(.05,.206,f"No flag for this operation  ·  D = {score:.2f}, E = {excess:.2f}",
             fontsize=11.8, weight="bold", color=BLUE)
    fig.text(.05,.153,"One waveform cannot clear the whole run.",fontsize=10.8,color=MUTED)
    fig.text(.545,.206,"Below the peer range  ·  RawTrace lead",
             fontsize=11.8,weight="bold",color=ORANGE)
    fig.text(.545,.153,"A review lead, not evidence of a chemical cause.",fontsize=10.8,color=MUTED)
    fig.add_artist(Line2D([.045,.955],[.106,.106], transform=fig.transFigure, color="#C6D5D0", lw=1))
    fig.text(.047,.048,"IN THE REPORT",weight="bold",color=TEAL,fontsize=9.6)
    fig.text(.185,.048,"Open matching target and peer images when verified. Native numeric fields have no source image.",
             color=MUTED,fontsize=10.2)
    path=ROOT / "docs/assets/low_read_walkthrough.png"
    fig.savefig(path, dpi=160, facecolor=PAPER, metadata={"Software":"QPM Sentinel documentation"})
    plt.close(fig)


if __name__ == "__main__":
    draw()
