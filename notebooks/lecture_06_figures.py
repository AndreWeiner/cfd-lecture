"""Generate Lecture 6 diagrams with LaTeX labels.

From the repository root: python notebooks/lecture_06_figures.py
The grid is schematic. The corner flow is sampled from (u,v)/U=(x/L,-y/L).
"""
import argparse
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figure_style import WIDTH_MM, figure_style
from figure_utils import save_theme_variants


WIDTH = WIDTH_MM["double"] / 25.4
HERE = Path(__file__).resolve().parent


def dimension(ax, start, end, label, offset):
    ink = mpl.rcParams["text.color"]
    ax.annotate("", end, start, arrowprops=dict(
        arrowstyle="<->", color=ink, linewidth=0.85, shrinkA=0, shrinkB=0))
    midpoint = (np.array(start) + end) / 2 + offset
    ax.text(*midpoint, label, ha="center", va="center")


def grid():
    fig = plt.figure(figsize=(WIDTH, 3.08))
    ax = fig.add_axes([.01, .02, .98, .96], aspect="equal")
    ax.set(xlim=(-1.05, 7.15), ylim=(-.72, 4.65))
    ax.axis("off")
    ink = mpl.rcParams["text.color"]
    x, y = np.meshgrid(np.arange(7), np.arange(5) * .85)
    ax.plot(x, y, color=ink, lw=.65, alpha=.42)
    ax.plot(x.T, y.T, color=ink, lw=.65, alpha=.42)
    ax.plot(x, y, ".", ms=4, color=ink)
    ax.plot(3, 1.7, "o", ms=7, color="C0", zorder=3)
    for k, shift in enumerate(["-1", "", "+1"]):
        ax.text(2+k, -.3, f"$i{shift}$", ha="center", va="top")
        ax.text(-.18, (k+1)*.85, f"$j{shift}$", ha="right", va="center")
    dimension(ax, (0, 4.05), (6, 4.05), "$L_x$", (0, .24))
    dimension(ax, (6.43, 0), (6.43, 3.4), "$L_y$", (.39, 0))
    # Spacing arrows sit inside a cell to leave their endpoints visible.
    dimension(ax, (3, 2.98), (4, 2.98), r"$\Delta x$", (0, .21))
    dimension(ax, (4.28, .85), (4.28, 1.7), r"$\Delta y$", (.37, 0))
    return fig


def corner_flow():
    fig = plt.figure(figsize=(WIDTH, 3.50))
    ax = fig.add_axes([.09, .16, .55, .81], aspect="equal")
    ink = mpl.rcParams["text.color"]
    xy = np.linspace(0, 1, 6)
    x, y = np.meshgrid(xy, xy)
    ax.plot(x, y, color=ink, alpha=.26, lw=.65)
    ax.plot(x.T, y.T, color=ink, alpha=.26, lw=.65)
    ax.scatter(x, y, s=6, c=ink)
    # Components are dimensionless. One speed U occupies 0.145 axis units.
    options = dict(angles="xy", scale_units="xy", scale=1/.145, width=.006,
                   minlength=0, pivot="tail", zorder=3)
    arrows = ax.quiver(x, y, x, -y, color="C0", **options)
    ax.quiver(.6, .8, .6, -.8, color="C1", **options)
    ax.plot(.6, .8, "o", mfc="none", mec="C1", ms=7, zorder=4)
    ax.set(xlim=(-.035, 1.18), ylim=(-.045, 1.04), xticks=xy, yticks=xy,
           xlabel="$x/L$", ylabel="$y/L$")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.65, .77, "Prescribed velocity")
    fig.text(.65, .66, r"$(u,v)/U=(x/L,-y/L)$")
    fig.text(.65, .48, "Circled node")
    fig.text(.65, .38, r"$(x_i,y_j)/L=(0.6,0.8)$")
    fig.text(.65, .28, r"$(u_{i,j},v_{i,j})/U=(0.6,-0.8)$")
    ax.quiverkey(arrows, .66, .16, 1, "$U$", coordinates="figure",
                 labelpos="E", color="C0")
    return fig


def boundaries():
    fig = plt.figure(figsize=(WIDTH, 3.40))
    ax = fig.add_axes([.01, .01, .98, .98], aspect="equal")
    ax.set(xlim=(-1.0, 2.0), ylim=(-.22, 1.24))
    ax.axis("off")
    ink = mpl.rcParams["text.color"]
    for xs, ys in [([0, 0], [0, 1]), ([1, 1], [0, 1]), ([0, 1], [0, 0])]:
        ax.plot(xs, ys, color=ink, ls="--", lw=1.6)
    ax.plot([0, 1], [1, 1], color="C0", lw=2.2)
    xi = np.linspace(0, 1, 201)
    shape = np.where(xi <= .5, np.sin(2*np.pi*xi)**2, 0)
    # Compress only the profile amplitude to fit above the square.
    profile_y = 1 + .13*shape
    ax.fill_between(xi, 1, profile_y, color="C0", alpha=.20)
    ax.plot(xi, profile_y, color="C0", lw=1.6)
    ax.text(.25, 1.15, r"$f(x/L)$", ha="center", va="bottom")
    ax.text(.5, .94, r"Top inflow: $\varphi(x,L,t)=g(x,t)$",
            ha="center", va="top")
    ax.text(.5, .83,
            r"$g(x,t)=\varphi_{\mathrm{ref}}(1-e^{-t/\tau})f(x/L)$",
            ha="center", va="top")
    ax.text(.5, .52, "Initial condition", ha="center", va="bottom")
    ax.text(.5, .43, r"$\varphi(x,y,0)=0$", ha="center", va="top")
    ax.text(-.06, .53, "Left wall", ha="right", va="bottom")
    ax.text(-.06, .47, r"$\partial\varphi/\partial x=0$", ha="right", va="top")
    ax.text(1.06, .53, "Right outflow", ha="left", va="bottom")
    ax.text(1.06, .47, r"$\partial\varphi/\partial x=0$", ha="left", va="top")
    ax.text(.5, -.11, r"Bottom wall: $\partial\varphi/\partial y=0$", ha="center")
    return fig


def global_indices():
    fig = plt.figure(figsize=(WIDTH, 3.05))
    ax = fig.add_axes([.10, .16, .45, .80], aspect="equal")
    ink = mpl.rcParams["text.color"]
    xy = np.arange(4)
    x, y = np.meshgrid(xy, xy)
    ax.plot(x, y, color=ink, lw=.7, alpha=.36)
    ax.plot(x.T, y.T, color=ink, lw=.7, alpha=.36)
    ax.plot([0, 2], [1, 1], color="C1")
    ax.plot([1, 1], [0, 2], color="C1")
    for j in xy:
        for i in xy:
            k = i + 4*j
            if k == 5:
                shape, color = "round,pad=0.25", "C0"
            elif k in (1, 4, 6, 9):
                shape, color = "circle,pad=0.28", "C1"
            else:
                shape, color = "circle,pad=0.24", "none"
            ax.text(i, j, f"${k}$", ha="center", va="center",
                    bbox=dict(boxstyle=shape, edgecolor=color, linewidth=1.5,
                              facecolor=mpl.rcParams["axes.facecolor"]))
    ax.set(xlim=(-.41, 3.38), ylim=(-.35, 3.36), xticks=xy, yticks=xy,
           xlabel="$i$", ylabel="$j$")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.56, .80, r"Global index $k=i+4j$")
    fig.text(.56, .61, r"Matrix row $5$: node $(1,1)$")
    fig.text(.56, .45, "Stencil columns in row 5")
    fig.text(.56, .30, r"$1,\;4,\;5,\;6,\;9$")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "media")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(figure_style()):
        fig = plt.figure()
        fig.text(.1, .5, r"Spacing $\Delta x=L_x/(N_x-1)$")
        fig.savefig(BytesIO(), format="svg")
        plt.close(fig)
    for name, draw in [("uniform-grid", grid), ("corner-flow", corner_flow),
                       ("boundaries", boundaries), ("global-indices", global_indices)]:
        def styled_draw():
            # The theme helper resets rcParams first. Apply project typography
            # here so each new artist uses the same TeX renderer in both modes.
            mpl.rcParams.update(figure_style())
            mpl.rcParams.update({"svg.hashsalt": "mdfd-lecture-06"})
            return draw()

        save_theme_variants(styled_draw, args.out / f"mdfd-{name}.svg", transparent=False)


if __name__ == "__main__":
    main()
