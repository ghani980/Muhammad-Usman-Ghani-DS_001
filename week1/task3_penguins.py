"""Week 1 Task 3 — Distributions and relationships (penguins.csv).
Mohammad Usman Ghani (DS_001). Run: python task3_penguins.py

Missing-data decision (stated on every chart): rows are excluded only from
charts that need the missing field (pairwise/available-case). Nothing is
imputed. 2 penguins lack all measurements; 11 lack sex (9 of those have
measurements, 2 are the same fully-missing birds).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _week1_common import (BLUE, GREEN, GREY, ORANGE, data_dir, footnote,
                           save, title_block)

SPECIES_COLOURS = {"Adelie": BLUE, "Chinstrap": ORANGE, "Gentoo": GREEN}
BINS = np.arange(2500, 6501, 250)


def main():
    df = pd.read_csv(data_dir() / "penguins.csv")
    print(df.isna().sum().to_string())
    print(df.groupby("species")["body_mass_g"].agg(["count", "mean", "median", "std"]).round(1))

    # ---- 3.1 Distribution of body mass ------------------------------------
    mass = df["body_mass_g"].dropna()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.hist(mass, bins=BINS, color=BLUE, edgecolor="white", lw=0.4)
    ax.axvline(mass.median(), color=GREY, ls="--", lw=1.4)
    ax.annotate(f"median {mass.median():,.0f} g", (mass.median(), ax.get_ylim()[1] * 0.92),
                xytext=(8, 0), textcoords="offset points", fontsize=9.5, color="#444444")
    title_block(ax, "Body mass has two humps, suggesting two groups mixed together",
                "Histogram of penguin body mass (250 g bins)")
    ax.set_xlabel("Body mass (g)"); ax.set_ylabel("Penguins")
    ax.set_ylim(bottom=0)
    footnote(fig, f"n = {len(mass)} of 344 penguins; 2 excluded (all measurements missing). "
                  "No imputation.")
    save(fig, "task3a_body_mass_histogram.png")

    # ---- 3.2 Same distribution split by species (facets, shared axes) -----
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 6.5), sharex=True, sharey=True)
    for ax, (sp, g) in zip(axes, df.groupby("species")):
        vals = g["body_mass_g"].dropna()
        ax.hist(vals, bins=BINS, color=SPECIES_COLOURS[sp], edgecolor="white", lw=0.4)
        ax.set_ylabel("Penguins")
        ax.annotate(f"{sp}  (n = {len(vals)}, mean {vals.mean():,.0f} g)",
                    (0.98, 0.88), xycoords="axes fraction", ha="right",
                    fontsize=10.5, fontweight="bold", color=SPECIES_COLOURS[sp])
        ax.set_ylim(bottom=0)
    axes[-1].set_xlabel("Body mass (g)")
    fig.suptitle("Gentoo explain the heavy hump; Adelie and Chinstrap overlap almost completely",
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    footnote(fig, "Same 250 g bins and shared axes in every panel. n = 342 of 344; "
                  "2 excluded (measurements missing: 1 Adelie, 1 Gentoo). No imputation.")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    save(fig, "task3b_body_mass_by_species.png")

    # ---- 3.3 Simpson's paradox: bill length vs bill depth -----------------
    sub = df.dropna(subset=["bill_length_mm", "bill_depth_mm"])
    r_all = sub["bill_length_mm"].corr(sub["bill_depth_mm"])
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    for sp, g in sub.groupby("species"):
        r = g["bill_length_mm"].corr(g["bill_depth_mm"])
        ax.scatter(g["bill_length_mm"], g["bill_depth_mm"], s=26, alpha=0.75,
                   color=SPECIES_COLOURS[sp], label=f"{sp} (n = {len(g)}, r = {r:+.2f})",
                   edgecolors="white", linewidths=0.3)
        coef = np.polyfit(g["bill_length_mm"], g["bill_depth_mm"], 1)
        xs = np.linspace(g["bill_length_mm"].min(), g["bill_length_mm"].max(), 50)
        ax.plot(xs, np.polyval(coef, xs), color=SPECIES_COLOURS[sp], lw=2)
    coef_all = np.polyfit(sub["bill_length_mm"], sub["bill_depth_mm"], 1)
    xs = np.linspace(sub["bill_length_mm"].min(), sub["bill_length_mm"].max(), 50)
    ax.plot(xs, np.polyval(coef_all, xs), color=GREY, lw=2.4, ls="--",
            label=f"All penguins pooled (r = {r_all:+.2f})")
    title_block(ax, "Simpson's paradox: negative overall, positive within every species",
                "Bill length vs bill depth, coloured by species; lines are least-squares fits")
    ax.set_xlabel("Bill length (mm)"); ax.set_ylabel("Bill depth (mm)")
    ax.legend(fontsize=9, loc="lower left")
    footnote(fig, f"n = {len(sub)} of 344; 2 excluded (measurements missing). "
                  "Gentoo have long, shallow bills, which drags the pooled trend down.")
    save(fig, "task3c_simpsons_paradox.png")
    print(f"\nOverall r = {r_all:.3f}")
    for sp, g in sub.groupby("species"):
        print(sp, f"r = {g['bill_length_mm'].corr(g['bill_depth_mm']):.3f}",
              f"mean length {g['bill_length_mm'].mean():.1f} mm,",
              f"mean depth {g['bill_depth_mm'].mean():.1f} mm, n = {len(g)}")

    # ---- 3.4 Mean body mass by species and sex (grouped bars, zero base) --
    grp = (df.dropna(subset=["body_mass_g", "sex"])
             .groupby(["species", "sex"])["body_mass_g"]
             .agg(["mean", "count", "std"]).reset_index())
    grp["se"] = grp["std"] / np.sqrt(grp["count"])
    print("\n", grp.round(1).to_string(index=False))
    species = ["Adelie", "Chinstrap", "Gentoo"]  # sorted by overall mean mass
    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(len(species)); w = 0.36
    for i, (sex, colour) in enumerate([("FEMALE", ORANGE), ("MALE", BLUE)]):
        rows = grp[grp["sex"] == sex].set_index("species").loc[species]
        bars = ax.bar(x + (i - 0.5) * w, rows["mean"], width=w, color=colour,
                      label=sex.title(), yerr=rows["se"], capsize=4,
                      error_kw=dict(ecolor="#444444", lw=1))
        for bar, (_, row) in zip(bars, rows.iterrows()):
            ax.annotate(f"{row['mean']:,.0f}\n(n={int(row['count'])})",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 14), textcoords="offset points",
                        ha="center", fontsize=8.5)
    ax.set_xticks(x, species)
    ax.set_ylim(0, 6400)  # bars start at zero
    title_block(ax, "Males are heavier in every species, and Gentoo dwarf the other two",
                "Mean body mass by species and sex (error bars = ±1 standard error)")
    ax.set_ylabel("Mean body mass (g)")
    ax.legend(title="Sex")
    footnote(fig, "n = 333 of 344; 11 excluded (missing sex, including the 2 birds "
                  "missing all measurements). "
                  "Bars start at zero.")
    save(fig, "task3d_mass_by_species_and_sex.png")


if __name__ == "__main__":
    main()
