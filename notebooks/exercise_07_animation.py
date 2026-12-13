"""From the repository root: python notebooks/exercise_07_animation.py [output_dir]."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

from figure_style import WIDTH_MM, figure_style
from plume_transport import ANGLES, DT, END, START, plume


def export(output):
    output.mkdir(parents=True, exist_ok=True)
    pixels = 192
    xy = (np.arange(pixels)+0.5)/pixels
    grid = np.stack(np.meshgrid(xy, xy), axis=-1)
    directions = np.column_stack((np.cos(np.deg2rad(ANGLES)), np.sin(np.deg2rad(ANGLES))))
    steps = np.arange(0, round(END/DT)+1, 2)
    width = WIDTH_MM["double"]/25.4
    for theme in ("light", "dark"):
        with plt.style.context("dark_background" if theme == "dark" else "default"):
            plt.rcParams.update(figure_style())
            bg = "#111111" if theme == "dark" else "white"
            fig = plt.figure(figsize=(width, 2.75), facecolor=bg)
            images = []
            for direction, left, angle in zip(directions, [0.08,0.36,0.64], ANGLES):
                ax = fig.add_axes([left,0.20,0.23,0.61])
                im = ax.imshow(plume(grid,START),origin="lower",extent=[0,1,0,1],
                               vmin=0,vmax=1,cmap="viridis")
                path = np.array([START,START+END*direction])
                ax.plot(*path.T, color="white", linewidth=.8, linestyle=":")
                ax.set(title=rf"${angle}^\circ$",xlabel=r"$x/L$",xticks=[0,.5,1],yticks=[0,.5,1])
                if angle == 0:
                    ax.set_ylabel(r"$y/L$")
                images.append(im)
            fig.colorbar(images[0],cax=fig.add_axes([0.90,0.20,0.016,0.61]),label=r"$\varphi$")
            stamp = fig.text(.48,.93,"",ha="center",va="center")
            path = output/f"fv-exact-plume-{theme}.mp4"
            writer = FFMpegWriter(fps=20,codec="libx264",extra_args=["-pix_fmt","yuv420p","-movflags","+faststart"])
            with writer.saving(fig,str(path),dpi=144):
                for step in steps:
                    for image, direction in zip(images,directions):
                        image.set_data(plume(grid,START+step*DT*direction))
                    stamp.set_text(r"$tU/L=%.3f$" % (step*DT))
                    writer.grab_frame(facecolor=bg)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path(__file__).with_name("media"))
    export(parser.parse_args().output)
