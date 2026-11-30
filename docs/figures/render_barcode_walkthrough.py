"""Render a README illustration from invented inputs only; run with pinned dependencies."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from qpm_reference_qualification import classify_barcode_outcomes
from qpm_weighted_deviation import weighted_deviation


BG, INK, MUTED = "#FBFCFA", "#193840", "#50676D"
RED, BLUE, TEAL = "#BA4C15", "#0072B2", "#10786E"
RULE = "#DCE4E2"


def example():
    # Every value here is invented. Labels are assigned from reads, before the
    # invented operations are generated, exactly to avoid waveform-based grouping.
    reads = np.array([7_300_000, 350_000, 7_800_000, 7_400_000])
    bars = pd.DataFrame(dict(observation_id="synthetic", material_type="DNA",
                             is_control=False, planned_order=np.arange(1, 5), read_count=reads))
    classified = classify_barcode_outcomes(bars)
    affected = classified["grouping_label"].eq("low_yield_candidate").to_numpy()
    comparison = classified["grouping_label"].eq("comparison_candidate").to_numpy()
    assert np.array_equal(affected, [False, True, False, False])
    assert comparison.sum() == 3 and classified["allocation_basis"].eq("equal_assumed").all()
    x = np.linspace(0, 1, 32)
    # Relative order is specified by this illustration, not selected using D
    # and not claimed to be the result of an earliest-event scan.
    xp = [0, .13, .26, .45, .65, .84, 1.]
    operations = [
        ("Aspiration", [0, -12, -24, -38, -48, -64, -55], [0, -12, -26, -76, -119, -109, -94]),
        ("Dispense", [0, 4, 17, 42, 61, 76, 39], [0, 2, 18, 53, 118, 107, 12]),
    ]
    all_curves = []
    for name, typical_points, low_points in operations:
        typical, low = np.interp(x, xp, typical_points), np.interp(x, xp, low_points)
        # Each row represents the same assigned DNA path in each operation.
        waves = np.stack([typical * .91 + 2.8 * np.sin(2 * np.pi * x),
                          low, typical, typical * 1.10 - 2.2 * np.sin(2 * np.pi * x)])
        median = np.median(waves[comparison], axis=0)
        score = weighted_deviation(np.median(waves[affected], axis=0), median)
        assert "timing" not in score["waveform_component_mask"]
        all_curves.append((name, waves, median, score["waveform_deviation_score"]))
    return reads, affected, comparison, 100*x, all_curves


def render():
    reads, affected, comparison, progress, operations = example()
    fig = plt.figure(figsize=(11.5, 5.15), facecolor=BG)
    gs = fig.add_gridspec(1, 3, left=.067, bottom=.285, right=.974, top=.655,
                          wspace=.40, width_ratios=(.92, 1, 1))
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    fig.text(.033, .939, "BARCODE INVESTIGATION  /  SYNTHETIC EXAMPLE",
             color=TEAL, size=9.4, weight="bold")
    fig.text(.033, .858, "Follow one low-yield barcode from aspiration to dispense",
             color=INK, weight="bold", size=20.0)

    styles = [
        Line2D([], [], color=RED, lw=2.8, label="Low-yield DNA path (1)"),
        Line2D([], [], color=BLUE, lw=2.2, ls="--", label="Comparison median (3 paths)"),
        Line2D([], [], color=BLUE, lw=1.1, alpha=.45, label="Individual comparison paths"),
    ]
    fig.legend(handles=styles, loc="upper left", bbox_to_anchor=(.032, .823),
               borderaxespad=0, frameon=False, ncol=3, fontsize=9.7,
               labelcolor=INK, handlelength=2.6, columnspacing=2.0)

    names = ["a   Assigned reads", "b   Earlier: aspiration", "c   Later: dispense"]
    for ax, name in zip(axes, names):
        ax.set_facecolor(BG)
        ax.set_title(name, loc="left", pad=8, size=13, color=INK, weight="bold")
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=RULE, lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A9B9B9")
        ax.tick_params(axis="both", labelsize=9.6, colors=MUTED, length=3)
        ax.xaxis.label.set_color(INK)
        ax.yaxis.label.set_color(INK)

    orders = np.arange(1, len(reads)+1)
    bars = axes[0].bar(orders, reads/1e6, width=.65,
                       color=[RED if flag else BLUE for flag in affected], zorder=2)
    for rect, flag, value in zip(bars, affected, reads):
        if flag:
            rect.set_edgecolor(INK)
            rect.set_linewidth(.9)
        axes[0].text(rect.get_x()+rect.get_width()/2, rect.get_height()+.22,
                     f"{value/1e6:g}", ha="center", va="bottom",
                     fontsize=10.5, weight="bold" if flag else "normal",
                     color=RED if flag else INK)
    axes[0].set(xticks=orders, yticks=[0, 2, 4, 6, 8], ylim=(0, 9),
                xlabel="DNA barcode", ylabel="Assigned reads (millions)")
    for ax, (name, waves, median, score) in zip(axes[1:], operations):
        for wave in waves[comparison]:
            ax.plot(progress, wave, color=BLUE, alpha=.45, lw=1.05)
        ax.plot(progress, median, color=BLUE, linestyle="--", linewidth=2.2)
        ax.plot(progress, waves[affected][0], color=RED, linewidth=2.7)
        ax.set(xlim=(0, 100), xticks=[0, 50, 100], xlabel="Operation progress (%)")
        ax.set_ylim((-131, 4) if name=="Aspiration" else (-4, 131))
        ax.set_yticks([-120, -80, -40, 0] if name=="Aspiration" else [0, 40, 80, 120])
        ax.set_ylabel("QPM (centered counts)")
        ax.text(.945, .91 if name=="Aspiration" else .095, f"D = {score:.2f}",
                transform=ax.transAxes, ha="right", va="center", color=INK,
                fontsize=9.5, fontweight="bold",
                bbox=dict(facecolor=BG, edgecolor=RULE, boxstyle="round,pad=.27"))
    fig.add_artist(Line2D([.033, .97], [.165, .165], transform=fig.transFigure,
                          lw=1, color=RULE))
    fig.text(.034, .105, "Reading the traces", color=TEAL, weight="bold", size=10.7)
    fig.text(.034, .052,
             "DNA 2 differs at both illustrated steps. With one low-yield path, the same-run result is descriptive—not a cause.",
             color=INK, size=10.1)
    output = ROOT / "docs/assets/barcode_walkthrough.png"
    fig.savefig(output, dpi=160, facecolor=BG, metadata={"Software": "QPM Sentinel documentation"})
    plt.close(fig)


if __name__ == "__main__":
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelsize": 10.1, "pdf.fonttype": 42, "ps.fonttype": 42}):
        render()
