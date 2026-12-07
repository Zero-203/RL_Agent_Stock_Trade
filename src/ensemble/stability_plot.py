"""Side-by-side validation Sharpe distributions for the P5 supplement."""

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def plot(rows, path):
    """Draw individual runs and descriptive spread on one shared scale."""
    labels = {"ppo": "PPO", "recurrentppo": "RecurrentPPO", "sac": "SAC", "tqc": "TQC"}
    points = [(42, "o", "#007B80"), (2024, "D", "#BE570A"), (2026, "^", "#6654B5")]
    data = {(r["source"], r["algorithm"]): r for r in rows}
    ink, muted = "#172D44", "#50647A"
    fig = Figure(figsize=(13, 6.2), facecolor="white")
    panels = fig.subplots(1, 2, sharex=True)
    fig.subplots_adjust(left=.13, right=.85, bottom=.19, top=.76, wspace=.68)
    fig.text(.035, .93, "Validation Sharpe across training seeds", size=19, weight="bold", color=ink)
    fig.text(.035, .88, "SSE48    /    2021–2022    /    No threshold    /    Higher Sharpe is better",
             size=11, color=muted)
    handles = [Line2D([], [], marker=m, color=c, linestyle="none", markersize=8, label=f"Seed {s}")
               for s, m, c in points]
    handles.append(Line2D([], [], marker="|", markersize=12, markeredgewidth=2,
                          color=ink, lw=2, label="Mean ± 1 sample SD"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, .065), labelcolor=ink, fontsize=11)
    fig.text(.5, .032, "Both panels use the same three models per algorithm. The bars show variation across training seeds.",
             ha="center", color=muted, size=10)

    for panel, (source, title) in zip(panels, [("archive", "Original archive"), ("replay", "CPU replay")]):
        panel.set_title(title, loc="left", color=ink, size=14, weight="bold", pad=16)
        panel.text(1.045, 1.065, "Mean ± SD", transform=panel.transAxes, color=muted, size=11)
        panel.set_ylim(3.5, -.5)
        panel.set_yticks(range(4), labels.values() if source == "archive" else [""] * 4)
        panel.tick_params(length=0, pad=8, colors=muted)
        panel.tick_params(axis="y", labelsize=12, colors=ink)
        panel.xaxis.set_major_locator(MaxNLocator(nbins=6))
        panel.grid(axis="x", color="#E0E7ED", lw=.8)
        panel.spines[:].set_visible(False)
        panel.axvline(0, color="#9FB0BE", lw=1)
        for index, algorithm in enumerate(labels):
            row = data[source, algorithm]
            if index:
                panel.axhline(index - .5, color="#E0E7ED", lw=.8)
            # Stagger the three seeds so near-identical scores remain visible.
            for offset, (seed, marker, color) in zip((-.27, -.08, .11), points):
                panel.plot(row[f"seed_{seed}"], index + offset, marker=marker,
                           color=color, ms=7.5, linestyle="none")
            mean, sd = row["mean"], row["sd"]
            panel.errorbar(mean, index + .31, xerr=sd, fmt="|", ms=10, mew=2,
                           color=ink, lw=2, capsize=0)
            panel.text(1.045, index, f"{mean:.3f} ± {sd:.3f}", va="center",
                       transform=panel.get_yaxis_transform(), size=11, color=ink)
    fig.savefig(path, dpi=180, format="png", bbox_inches="tight", pad_inches=.2)
