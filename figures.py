"""Two figures from results/."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BLUE, ORANGE, GRAY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#b3b3b3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def start(title, note, box):
    fig = plt.figure(figsize=(7.2, 4.0))
    fig.text(.02, .94, title, fontsize=12.5, fontweight="bold")
    fig.text(.02, .88, note, fontsize=9, color=MUTED)
    ax = fig.add_axes(box)
    ax.tick_params(length=0)
    return fig, ax


t = pd.read_csv("results/validation.csv")
t = t[t["sample"].str.startswith("snapshot")].copy()
t["year"] = t["sample"].str[9:13].astype(int) + 1
fig, ax = start("The model is right on average, but not in every year", "Observed / expected events in each year, all vintages (log scale). 1 = correct. Band = 0.75 to 1.33", [.09, .11, .87, .70])
ax.axhspan(.75, 1.33, color="#eef4fc")
ax.axhline(1, color=MUTED, lw=1)
for c, col, name, dx in (("oe_default", BLUE, "Defaults", -.09), ("oe_prepay", ORANGE, "Prepayments", .09)):
    ax.plot(t.year + dx, t[c], "o", ms=9, color=col, mec="white", mew=1.5, label=name)
r = t[t.year == 2020].iloc[0]
ax.text(2020.12, r.oe_default, "2020: 8.1 (COVID forbearance,\nnot in the main test)", va="center", fontsize=9)
ax.set_yscale("log")
ax.set_ylim(.45, 11)
ax.set_xlim(2016.6, 2026.2)
ax.set_yticks([.5, .75, 1, 1.33, 2, 4, 8], ["0.5", "0.75", "1", "1.33", "2", "4", "8"])
ax.minorticks_off()
ax.set_xticks(t.year)
ax.grid(axis="y", color=GRID)
ax.legend(frameon=False, loc="upper right", ncols=1, borderpad=0)
fig.savefig("figures/1_calibration_by_year.png", dpi=200)

h = pd.read_csv("results/haircut.csv")
names = {"base": "No stress", "hpi_-25": "House prices -25%", "rate_+300": "Rates +3 points", "combined": "Both"}
fig, ax = start("Interest rates drive the haircut, not defaults", "Haircut on a pool of 2,000 current loans, June 2026. 95% intervals from resampled loans", [.24, .11, .70, .70])
for i, x in enumerate(h.itertuples()):
    ax.barh(i, 100 * x.haircut, height=.5, color=BLUE if x.scenario == "combined" else GRAY)
    ax.plot([100 * x.lo, 100 * x.hi], [i, i], color=INK, lw=1.5)
    ax.text(100 * x.hi + .6, i, f"{100 * x.haircut:.1f}%", va="center", fontweight="bold")
ax.set_yticks(range(len(h)), [names[s] for s in h.scenario], color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 34)
ax.set_xticks([0, 10, 20, 30], ["0%", "10%", "20%", "30%"])
ax.grid(axis="x", color=GRID)
fig.savefig("figures/2_haircut.png", dpi=200)
