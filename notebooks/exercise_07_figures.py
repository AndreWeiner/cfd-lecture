"""From the repository root: python notebooks/exercise_07_figures.py [output_dir]."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figure_style import WIDTH_MM, figure_style
from figure_utils import save_theme_variants
from matplotlib.collections import PolyCollection
from plume_transport import square_mesh


def meshes():
    plt.rcParams.update(figure_style())
    width = WIDTH_MM["double"]/25.4
    fig, axes = plt.subplots(1, 3, figsize=(width, 0.39*width), layout="constrained")
    for ax, title in zip(axes, ["Cartesian", "Triangles", "Polygons"]):
        points, cells = square_mesh(title)
        ax.add_collection(PolyCollection([points[c] for c in cells], facecolors="none",
                                         edgecolors=plt.rcParams["text.color"], linewidths=0.4))
        ax.set(aspect="equal", title=title, xlabel=r"$x/L$", xticks=[0, 0.5, 1],
               yticks=[0, 0.5, 1], xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
    axes[0].set_ylabel(r"$y/L$")
    return fig


def crosswind():
    """Local coordinates for a plume travelling at 45 degrees."""
    plt.rcParams.update(figure_style())
    fig, ax = plt.subplots(figsize=(4.8, 2.5), layout="constrained")
    u = np.array([1., 1.])/np.sqrt(2)
    n = np.array([-u[1], u[0]])
    foot = .85*u
    sample = foot + .58*n
    ax.plot(*np.array([-.45*u, 1.55*u]).T, color="C0")
    ax.annotate("", xy=1.55*u, xytext=1.25*u, arrowprops=dict(arrowstyle="->", color="C0"))
    ax.text(*(1.58*u), r"$\mathbf{u}$")
    ax.plot(*np.array([foot,sample]).T, color="C1", linestyle="--")
    ax.text(*(foot+.32*n+.08*u), r"$s_P$")
    ax.plot(*sample, "o", color="C1")
    ax.annotate(r"$P$", sample, xytext=(-12, 3), textcoords="offset points")
    ax.plot(0,0,"o",color="C0")
    ax.annotate(r"$\mathbf{x}_c$", (0,0), xytext=(6,-8), textcoords="offset points")
    ax.annotate("", xy=.65*n, xytext=(0,0), arrowprops=dict(arrowstyle="->", color="C1"))
    ax.text(*(.75*n), r"$\mathbf{n}_\perp$", ha="right")
    ax.set(aspect="equal", xlim=(-.95,1.52), ylim=(-.45,1.48))
    ax.axis("off")
    return fig


def sketch_axes(count, height):
    plt.rcParams.update(figure_style())
    fig, axes = plt.subplots(1, count, figsize=(WIDTH_MM["double"]/25.4, height),
                             layout="constrained", squeeze=False)
    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.axis("off")
    return fig, axes[0]


def arrow(ax, start, end, color):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=1.5, shrinkA=0, shrinkB=0))


def cell_geometry():
    fig, (ax, fan) = sketch_axes(2, 2.45)
    ax.plot([0, 2, 0, 0], [0, 0, 1, 0], color="C0")
    for x, y, label, offset in [(0, 0, r"$A=(0,0)$", (-25,-14)),
                                (2, 0, r"$B=(2,0)$", (-15,-14)),
                                (0, 1, r"$C=(0,1)$", (-12,6))]:
        ax.plot(x, y, "o", color="C0", ms=4)
        ax.annotate(label,(x,y),xytext=offset,textcoords="offset points")
    arrow(ax,(.26,0),(1.54,0),"C0")
    arrow(ax,(0,.15),(0,.80),"C0")
    arrow(ax,(1,0),(1,-.42),"C1")
    ax.text(1.07,-.32,r"$\mathbf{S}_{AB}$")
    ax.set(xlim=(-.48,2.38),ylim=(-.53,1.34),title="Triangular cell")
    vertices = np.array([[0,.3],[.65,0],[1.68,.22],[1.91,.96],[1.12,1.42],[.24,1.16]])
    center = vertices.mean(axis=0)
    for point in vertices:
        fan.plot(*np.stack([center,point]).T, "--", color="C1", lw=1)
    fan.add_patch(plt.Polygon(vertices,fill=False,edgecolor="C0",lw=1.6))
    fan.plot(*center,"o",color="C1",ms=4)
    fan.set(xlim=(-.24,2.15),ylim=(-.18,1.60),title="Polygon divided into triangles")
    return fig


def face_values():
    fig, (ax,) = sketch_axes(1, 2.32)
    for left, width in [(0,2),(2,3)]:
        ax.add_patch(plt.Rectangle((left,0),width,1.38,fill=False,edgecolor="C0"))
    ax.plot([2,2],[0,1.38],color="C1",lw=2.3)
    ax.plot([1,3.5],[.69,.69],"--",color="C7",lw=1)
    for x, label in [(1,r"$P,\ \varphi_P$"),(2,r"$f,\ \varphi_f$"),(3.5,r"$N,\ \varphi_N$")]:
        ax.plot(x,.69,"o",color="C1" if x==2 else "C0",ms=5)
        ax.text(x,.48,label,ha="center",va="top")
    arrow(ax,(2,1.07),(2.65,1.07),"C1")
    ax.text(2.76,1.02,r"$\mathbf{S}_f$")
    for y, right, label in [(-.20,2,r"$\lambda_f d$"),(-.61,3.5,r"$d$")]:
        ax.annotate("",xy=(right,y),xytext=(1,y),arrowprops=dict(
            arrowstyle="<->",color=plt.rcParams["text.color"],shrinkA=0,shrinkB=0))
        ax.text((1+right)/2,y-.05,label,va="top",ha="center")
    ax.set(xlim=(-.2,5.2),ylim=(-.94,1.55))
    return fig


def upstream_cells():
    fig, axes = sketch_axes(2, 2.45)
    for ax, slope in zip(axes, (0,1)):
        for edge in (-1.5,-.5,.5,1.5):
            ax.plot([edge,edge],[-1.5,1.5],color="C7",lw=.8)
            ax.plot([-1.5,1.5],[edge,edge],color="C7",lw=.8)
        x,y=np.meshgrid([-1,0,1],[-1,0,1])
        ax.scatter(x,y,s=12,color="C0")
        ax.text(.10,-.27,r"$P$")
        ax.plot([-1.4,1.4],[-1.4*slope,1.4*slope],"--",color="C1")
        arrow(ax,(.61,.61*slope),(1.31,1.31*slope),"C1")
        ax.set(title=rf"$\theta={45*slope}^\circ$",xlim=(-1.6,1.6),ylim=(-1.6,1.6))
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", nargs="?", type=Path, default=Path(__file__).with_name("media"))
    output = parser.parse_args().output_dir
    for draw, stem in [(cell_geometry, "geometry"), (face_values, "face"), (upstream_cells, "upstream")]:
        save_theme_variants(draw, output / f"fv-task-{stem}.svg", transparent=False)
    save_theme_variants(crosswind, output / "fv-crosswind.svg", transparent=False)
    save_theme_variants(meshes, output / "fv-exercise-mesh.svg",
                        transparent=False)
