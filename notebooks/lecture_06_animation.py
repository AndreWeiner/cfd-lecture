"""Reproduce the corner-flow movies: python notebooks/lecture_06_animation.py"""
import argparse
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np

from corner_flow import solve
from figure_style import WIDTH_MM, figure_style


def export(out, times, fields, dark, stem):
    theme = "dark" if dark else "light"
    background = "#111111" if dark else "white"
    with plt.style.context("dark_background" if dark else "default"), mpl.rc_context(figure_style()):
        fig = plt.figure(figsize=(round(WIDTH_MM["double"]/25.4*72)/72, 260/72), facecolor=background)
        axes = [fig.add_axes([left, .18, .34, .68]) for left in (.09, .49)]
        meshes = []
        for ax, title, data in zip(axes, ["Upwind convection", "Central convection"], fields):
            x = np.linspace(0, 1, data.shape[-1])
            mesh = ax.pcolormesh(x, x, data[0], shading="nearest", cmap="viridis", vmin=-0.01, vmax=1)
            meshes.append(mesh)
            ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="$x/L$", title=title,
                   xticks=[0, .5, 1], yticks=[0, .5, 1])
        axes[0].set_ylabel("$y/L$")
        fig.colorbar(meshes[0], cax=fig.add_axes([.87, .18, .022, .67]),
                     label=r"$\varphi/\varphi_{\mathrm{ref}}$")
        stamp = fig.text(.46, .96, "", ha="center")
        stamp.set_text("$tU/L=0.00$")
        fig.savefig(BytesIO(), format="png", dpi=100)
        writer = FFMpegWriter(fps=8, codec="libvpx-vp9", extra_args=["-pix_fmt","yuv420p","-threads","2"])
        with writer.saving(fig, out / f"{stem}-{theme}.webm", dpi=144):
            for frame, time in enumerate(times):
                stamp.set_text(f"$tU/L={time:.2f}$")
                for mesh, data in zip(meshes, fields):
                    mesh.set_array(data[frame].ravel())
                writer.grab_frame(facecolor=background)
        plt.close(fig)


def plot_profiles(out, profiles, dark):
    theme = "dark" if dark else "light"
    with plt.style.context("dark_background" if dark else "default"), mpl.rc_context(figure_style()):
        fig, ax = plt.subplots(figsize=(WIDTH_MM["double"]/25.4, 3.6), layout="constrained")
        fig.set_facecolor("#111111" if dark else "white")
        ax.set_facecolor(fig.get_facecolor())
        for (n, upwind), values in profiles.items():
            label = "Upwind" if upwind else "Central"
            ax.plot(np.linspace(0, 1, n), values, color="C0" if upwind else "C1",
                    ls="-" if n == 25 else "--", marker="o" if n == 49 else None,
                    markevery=3, ms=3, label=rf"{label}, ${n}\times{n}$")
        ax.set(xlabel="$x/L$", ylabel=r"$\varphi/\varphi_{\mathrm{ref}}$",
               xlim=(0, 1))
        ax.legend(loc="upper right", frameon=False)
        fig.savefig(out / f"mdfd-midheight-{theme}.svg")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "media")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    profiles = {}
    for n, stem in [(25, "mdfd-solution"), (49, "mdfd-solution-fine")]:
        movie_fields = []
        for upwind in (True, False):
            times, fields = solve(upwind, n=n, stride=1)
            profiles[n, upwind] = fields[-1, n//2, :].copy()
            movie_fields.append(fields[::5].copy())
        for dark in (False, True):
            export(out, times[::5], movie_fields, dark, stem)
    for dark in (False, True):
        plot_profiles(out, profiles, dark)
