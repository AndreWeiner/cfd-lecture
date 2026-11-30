"""From the repository root: python notebooks/lecture_05_figures.py

Requires NumPy, Matplotlib, LaTeX, dvipng and ffmpeg with libx264.
All coordinates and states are nondimensional.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np

from figure_style import WIDTH_MM, figure_style


GAMMA = 1.4
WIDTH = WIDTH_MM["double"] / 25.4


def primitive(q):
    rho, momentum, energy = q.T
    u = momentum / rho
    p = (GAMMA - 1) * (energy - 0.5 * momentum * u)
    return rho, u, p


def euler_flux(q):
    rho, u, p = primitive(q)
    return np.column_stack((q[:, 1], q[:, 1] * u + p, (q[:, 2] + p) * u)), (
        abs(u) + np.sqrt(GAMMA * p / rho)
    )


def rusanov(left, right):
    fl, al = euler_flux(left)
    fr, ar = euler_flux(right)
    return 0.5 * (fl + fr - np.maximum(al, ar)[:, None] * (right - left))


def godunov(left, right):
    # Convex flux: minimum on an increasing interval, maximum on a shock.
    fan_state = np.maximum(left, 0) + np.minimum(right, 0)
    return 0.5 * np.where(left <= right, fan_state**2, np.maximum(left**2, right**2))


def simulate(problem, cells=200, frames=49):
    bounds = (-1., 2.) if problem == "burgers" else (-0.5, 0.5)
    edges = np.linspace(*bounds, cells + 1)
    x = (edges[1:] + edges[:-1]) / 2
    dx = edges[1] - edges[0]
    if problem == "burgers":
        q = np.where(x < 0, 1.2, 0.4)
        nodal = q.copy()
        end = 1.0
    else:
        rho = np.where(x < 0, 1.0, 0.125)
        p = np.where(x < 0, 1.0, 0.1)
        q = np.column_stack((rho, np.zeros_like(x), p / (GAMMA - 1)))
        end = 0.2
    initial = q.copy()
    t = 0.0
    boundary_gain = np.zeros_like(q[0])
    history = []
    times = np.linspace(0, end, frames)
    for target in times:
        while t < target:
            # Copy the end states into ghost cells (transmissive boundaries).
            extended = np.concatenate((q[:1], q, q[-1:]))
            left, right = extended[:-1], extended[1:]
            if problem == "burgers":
                speed = np.max(abs(q))
                flux = godunov(left, right)
            else:
                speed = np.max(euler_flux(q)[1])
                flux = rusanov(left, right)
            dt = min((0.6 if problem == "burgers" else 0.8) * dx / speed, target - t)
            q = q - dt / dx * np.diff(flux, axis=0)
            boundary_gain += dt * (flux[0] - flux[-1])
            if problem == "burgers":
                n = np.pad(nodal, 1, mode="edge")
                slope = np.where(nodal >= 0, n[1:-1] - n[:-2], n[2:] - n[1:-1])
                nodal = nodal - dt / dx * nodal * slope
            t += dt
        np.testing.assert_allclose(dx * (q - initial).sum(axis=0), boundary_gain, atol=2e-13)
        if problem == "burgers":
            np.testing.assert_allclose(boundary_gain, 0.64 * t, atol=2e-13)
            history.append((q.copy(), nodal.copy()))
        else:
            history.append(primitive(q))
    return edges, times, history


def sod_star():
    """Match velocity behind the left isentropic fan and the right shock."""
    g = GAMMA
    a_left = np.sqrt(g)
    def fan_velocity(p):
        return 2 * a_left / (g - 1) * (1 - p**((g - 1) / (2 * g)))

    def shock_velocity(p):
        return (p - 0.1) * np.sqrt(2 / (0.125 * ((g + 1) * p + (g - 1) * 0.1)))

    lo, hi = 0.1, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        if fan_velocity(p) > shock_velocity(p):
            lo = p
        else:
            hi = p
    p = (lo + hi) / 2
    u = fan_velocity(p)
    tail = u - a_left * p**((g - 1) / (2 * g))
    shock = np.sqrt(((g + 1) * p + (g - 1) * 0.1) / (2 * 0.125))
    return p, u, (-a_left, tail, u, shock)


def exact_sod(x, t):
    left = x < 0
    rho, u, p = np.where(left, 1., 0.125), np.zeros_like(x), np.where(left, 1., 0.1)
    if t == 0:
        return rho, u, p
    ps, us, (head, tail, contact, shock) = sod_star()
    xi = x / t
    fan = (head < xi) & (xi < tail)
    u[fan] = 2 * (-head + xi[fan]) / (GAMMA + 1)
    a_ratio = 1 - (GAMMA - 1) * u[fan] / (-2 * head)
    rho[fan] = a_ratio**(2 / (GAMMA - 1))
    p[fan] = a_ratio**(2 * GAMMA / (GAMMA - 1))
    star = (tail <= xi) & (xi < shock)
    p[star], u[star] = ps, us
    rho[star & (xi < contact)] = ps**(1 / GAMMA)
    beta = (GAMMA - 1) / (GAMMA + 1)
    rho[star & (contact <= xi)] = 0.125 * (ps / 0.1 + beta) / (beta * ps / 0.1 + 1)
    return rho, u, p


def sod_profiles(out, theme, ink):
    time = 0.2
    x = np.linspace(-0.5, 0.5, 2001)
    initial = exact_sod(x, 0)
    final = exact_sod(x, time)
    head, tail, contact, shock = time * np.array(sod_star()[2])
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 4.9), sharex=True)
    fig.subplots_adjust(left=.12, right=.97, top=.85, bottom=.12, hspace=.19)
    for ax, index, label in zip(axes, [2, 0, 1], [r"Pressure $p$", r"Density $\rho$", r"Velocity $v$"]):
        ax.axvspan(head, tail, color="C0", alpha=.12)
        for location in (contact, shock):
            ax.axvline(location, color=ink, lw=.8, ls=":")
        ax.step(x, initial[index], where="post", color=ink, ls="--", lw=1, label=r"$t=0$")
        ax.plot(x, final[index], color="C0", label=r"$t=0.2$")
        ax.set(ylabel=label, ylim=(-.09, 1.12), yticks=[0, .5, 1])
    for location, label in [((head + tail)/2, "Rarefaction"), (contact, "Contact"), (shock, "Shock")]:
        axes[0].text(location, 1.05, label, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom")
    axes[-1].set(xlim=(-.5, .5), xlabel=r"Position $x$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.savefig(out / f"cl-sod-profiles-{theme}.svg")
    plt.close(fig)


def xt_axes(ax, limits):
    ax.set(xlim=limits, ylim=(0, 1), xlabel=r"$x$", ylabel=r"$t$")
    ax.spines[["top", "right"]].set_visible(False)


def characteristic_spacing(out, theme, ink):
    starts = np.array([-0.5, 0.5])
    times = np.array([0., 1.])
    fig, rows = plt.subplots(2, 2, figsize=(WIDTH, 4.9), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1.5]})
    for profile, paths, slope, sign in zip(*rows, [-1, 1], ["-", "+"]):
        profile.set(title=rf"$u_0(\xi)={sign}\xi,\quad u_0'(\xi)={sign}1$",
                    xlabel=r"Starting position $\xi$", ylabel=r"$u_0(\xi)$",
                    xlim=(-0.85, 0.85), ylim=(-0.85, 0.85),
                    xticks=starts, yticks=[-0.5, 0, 0.5])
        domain = np.array([-0.8, 0.8])
        profile.plot(domain, slope * domain, color=ink, lw=1)
        paths.set(title=rf"$X(\xi,t)=\xi(1{sign}t)$", ylabel=r"Time $t$",
                  xlabel=r"Position $x$", xlim=(-1.2, 1.2), ylim=(-0.06, 1.25),
                  xticks=[-1, -0.5, 0, 0.5, 1], yticks=[0, 0.5, 1])
        for ax in (profile, paths):
            ax.spines[["top", "right"]].set_visible(False)
        for xi, marker, color, line in zip(starts, ["o", "s"], ["C0", "C1"], ["-", "--"]):
            speed = slope * xi
            profile.plot(xi, speed, marker, color=color)
            paths.plot(xi + times * speed, times, line, color=color)
            paths.plot(xi, 0, marker, color=color)
        if slope < 0:
            paths.plot(0, 1, "o", color=ink, markersize=4)
            paths.text(0, 1.05, r"$t_*=1,\quad \partial X/\partial\xi=0$",
                       ha="center", va="bottom")
        else:
            paths.annotate("", (1, 1), (-1, 1),
                           arrowprops=dict(arrowstyle="<->", color=ink, lw=0.8))
            paths.text(0, 1.05, r"$t=1,\quad \partial X/\partial\xi=2$",
                       ha="center", va="bottom")
    fig.savefig(out / f"cl-smooth-spacing-{theme}.svg")
    plt.close(fig)


def riemann_initial_data(out, theme, ink):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), layout="constrained")
    for ax, left, right, title in zip(axes, [1, -0.5], [-0.5, 1],
                                      ["Shock data", "Rarefaction data"]):
        ax.set(title=title, xlabel=r"$x$", ylabel=r"$u(x,0)$",
               xlim=(-1, 1), ylim=(-0.85, 1.53), xticks=[-1, 0, 1],
               yticks=[-0.5, 0, 1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(0, lw=0.8, ls=":", color=ink)
        for x, state, label, color, style in [
                ([-1, 0], left, "L", "C0", "-"), ([0, 1], right, "R", "C1", "--")]:
            ax.plot(x, [state, state], style, color=color)
            ax.text(np.mean(x), state + 0.12, rf"$u_{label}={state:g}$", ha="center")
            ax.plot(0, state, "o", markerfacecolor=ax.get_facecolor(),
                    markeredgecolor=color, markersize=5)
    fig.savefig(out / f"cl-riemann-data-{theme}.svg")
    plt.close(fig)


def sketches(out, theme, ink):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), layout="constrained")
    for ax, states, title in zip(axes, [(1., -0.5), (-0.5, 1.)],
                                 ["Compression", "Expansion"]):
        l, r = states
        xt_axes(ax, (-1.4, 1.5))
        ax.set_title(title)
        for start in np.r_[np.arange(-1.4, 0, 0.22), np.arange(0.16, 1.51, 0.22)]:
            speed = l if start < 0 else r
            stop = min(1., -start / (speed - (l + r) / 2)) if l > r else 1.
            ax.plot([start, start + stop * speed], [0, stop], color="C0", lw=1)
        if l > r:
            ax.plot([0, (l + r) / 2], [0, 1], color="C3", label="Shock")
        else:
            for speed in np.linspace(l, r, 8):
                ax.plot([0, speed], [0, 1], "--", color="C1", lw=1,
                        label="Fan" if speed == l else None)
        ax.legend(loc="upper left", fontsize=9)
    fig.savefig(out / f"cl-characteristics-{theme}.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(WIDTH, 2.35), layout="constrained")
    ax.set(xlim=(-.62, 1.62), ylim=(-.27, 1.3))
    ax.axis("off")
    ax.fill_between([0, 1], 0, 1, color="C0", alpha=.09)
    for y, label in [(0, r"$t^n$"), (1, r"$t^{n+1}$")]:
        ax.plot([0, 1], [y, y], color=ink)
        ax.text(-.08, y, label, ha="right", va="center")
    for x, label in [(0, r"$x_{i-1/2}$"), (1, r"$x_{i+1/2}$")]:
        ax.plot([x, x], [0, 1], color=ink)
        ax.text(x, -.08, label, ha="center", va="top")
        ax.annotate("", (x+.16, .52), (x-.16, .52),
                    arrowprops=dict(arrowstyle="->", color="C0", lw=2))
    ax.text(-.23, .69, "Left flux", ha="center")
    ax.text(1.22, .69, "Right flux", ha="center")
    ax.text(.5, .5, r"cell $i$", ha="center", va="center")
    fig.savefig(out / f"cl-balance-{theme}.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(WIDTH, 2.7), layout="constrained")
    xt_axes(ax, (-1.6, 2.1))
    h, tail, u, s = sod_star()[2]
    ax.fill([0, h, tail], [0, 1, 1], color="C0", alpha=.13)
    for v in np.linspace(h, tail, 9):
        ax.plot([0, v], [0, 1], color="C0", lw=1)
    ax.plot([0, u], [0, 1], "--", color="C1")
    ax.plot([0, s], [0, 1], color="C3")
    for x, label in [((h + tail)/2, "Rarefaction"), (u, "Contact"), (s, "Shock")]:
        ax.text(x, 1.025, label, ha="center", transform=ax.get_xaxis_transform())
    ax.set_ylabel(r"$t$"); ax.set_yticks([0, .5, 1])
    fig.savefig(out / f"cl-sod-waves-{theme}.svg")
    plt.close(fig)


def godunov_flux_sketches(out, theme, ink):
    """Sample the two exact, nondimensional Riemann profiles at the fixed face."""
    limits = (-0.8, 1.55)
    for name, left, right in [("shock", 1.2, 0.4), ("rarefaction", -0.5, 1.)]:
        fig, (profile, flux) = plt.subplots(1, 2, figsize=(WIDTH, 2.85),
                                            layout="constrained")
        if left > right:
            speed = (left + right) / 2
            rays = [limits[0], speed, speed, limits[1]]
            states = [left, left, right, right]
            face_state = left
            profile.axvline(speed, color=ink, lw=0.8, ls=":")
            profile.set_xticks([0, speed], ["0", r"$s=0.8$"])
            extremum = "maximum"
        else:
            rays = [limits[0], left, right, limits[1]]
            states = [left, left, right, right]
            face_state = 0.
            profile.set_xticks([left, 0, right])
            extremum = "minimum"
        profile.plot(rays, states, color="C0")
        profile.axvline(0, color=ink, ls="--", lw=1)
        profile.plot(0, face_state, "o", color="C1")
        profile.set(title="State at the fixed face", xlim=limits, ylim=(-0.75, 1.55),
                    xlabel=r"Similarity coordinate $\zeta$", ylabel=r"$u$",
                    yticks=[right, left] if left > right else [left, 0, right])
        profile.text(-0.71, left + .11, r"$U_L$")
        profile.text(1.38, right + .11, r"$U_R$", ha="center")

        v = np.linspace(*limits, 240)
        flux.plot(v, v**2 / 2, color=ink, lw=0.8, ls=":")
        interval = np.linspace(min(left, right), max(left, right), 200)
        flux.plot(interval, interval**2 / 2, color="C0", lw=2)
        flux.plot([left, right], [left**2 / 2, right**2 / 2], "s", color="C0", ms=4)
        value = face_state**2 / 2
        flux.plot(face_state, value, "o", color="C1")
        flux.annotate(rf"$F_G={value:g}$", (face_state, value),
                      xytext=(-8, 8), textcoords="offset points", ha="right")
        flux.set(title=f"Flux {extremum} on the interval", xlim=limits,
                 ylim=(-0.09, 1.13), xlabel=r"State $v$", ylabel=r"$f(v)=v^2/2$",
                 xticks=[left, right], xticklabels=[r"$U_L$", r"$U_R$"])
        for ax in (profile, flux):
            ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(out / f"cl-godunov-{name}-{theme}.svg")
        plt.close(fig)


def video_writer():
    return FFMpegWriter(fps=12, codec="libx264", extra_args=["-pix_fmt", "yuv420p",
                         "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart"])


def naive_shock_movie(out, theme, simulation):
    edges, times, history = simulation
    centers = (edges[1:] + edges[:-1]) / 2
    fig, ax = plt.subplots(figsize=(WIDTH, 3))
    fig.subplots_adjust(left=.11, right=.97, bottom=.19, top=.82)
    exact, = ax.plot([], [], color="C0", label="Exact shock")
    nodes, = ax.plot(centers, history[0][1], "o", color="C1", fillstyle="none",
                     markersize=4, label="Nodal upwind")
    ax.set(xlim=(-0.1, 1), ylim=(0.27, 1.36), yticks=[0.4, 0.8, 1.2],
           xlabel=r"$x$", ylabel=r"$u(x,t)$")
    fig.legend(loc="upper left", bbox_to_anchor=(.08, 1), ncol=2, frameon=False)
    clock = fig.text(.96, .96, "", ha="right", va="top")
    writer = video_writer()
    with writer.saving(fig, out / f"cl-naive-shock-{theme}.mp4", dpi=150):
        for t, (_, nodal) in zip(times, history):
            front = 0.8 * t
            exact.set_data([edges[0], front, front, edges[-1]], [1.2, 1.2, 0.4, 0.4])
            nodes.set_ydata(nodal)
            clock.set_text(f"$t={t:.2f}$")
            writer.grab_frame()
    plt.close(fig)


def movie(out, theme, ink, problem, simulation):
    edges, times, history = simulation
    centers = (edges[:-1] + edges[1:]) / 2
    burgers = problem == "burgers"
    count = 1 if burgers else 3
    fig, axes = plt.subplots(count, 1, figsize=(WIDTH, 3 if burgers else 5),
                             sharex=True, squeeze=False)
    fig.subplots_adjust(left=.11, right=.97, bottom=.16 if burgers else .10,
                        top=.82 if burgers else .89, hspace=.13)
    axes = axes[:, 0]
    axes[-1].set_xlabel(r"$x$")
    clock = fig.text(.96, .96, "", ha="right", va="top")
    grid = np.linspace(edges[0], edges[-1], 2001)
    numerical, exact = [], []
    for ax, label, limits in zip(axes, ["$u$"] if burgers else [r"$\rho$", "$u$", "$p$"],
                                  [(0.28, 1.32)] if burgers else [(0, 1.08), (-.07, 1.06), (0, 1.08)]):
        ax.set(xlim=(edges[0], edges[-1]), ylim=limits, ylabel=label)
        numerical.append(ax.stairs(history[0][len(numerical)], edges, baseline=None,
                                   color="C0", label="Godunov" if burgers else "Rusanov"))
        exact.append(ax.plot([], [], "--", color=ink, lw=1.3, label="Exact")[0])
    if burgers:
        axes[0].set_xlim(-0.1, 1.)
        nodes, = axes[0].plot(centers, history[0][1], ":", color="C1", label="Nodal upwind")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.08, 1),
               ncol=len(labels), frameon=False)
    writer = video_writer()
    with writer.saving(fig, out / f"cl-{problem}-{theme}.mp4", dpi=150):
        for t, fields in zip(times, history):
            clock.set_text(f"$t={t:.3f}$")
            if burgers:
                nodes.set_ydata(fields[1])
                exact[0].set_data([edges[0], 0.8*t, 0.8*t, edges[-1]], [1.2, 1.2, 0.4, 0.4])
            else:
                for line, data in zip(exact, exact_sod(grid, t)):
                    line.set_data(grid, data)
            for line, data in zip(numerical, fields):
                line.set_data(values=data)
            writer.grab_frame()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "media")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(figure_style()), TemporaryDirectory() as tmp:
        fig, ax = plt.subplots()
        ax.set_xlabel(r"$F_{i+1/2},\ \rho u$")
        for ext in ("png", "svg"):
            fig.savefig(Path(tmp) / f"tex-probe.{ext}")
        plt.close(fig)
    runs = {"burgers": simulate("burgers", cells=300, frames=51), "sod": simulate("sod")}
    for theme, style, bg, ink in [("light", "default", "white", "#222222"),
                                  ("dark", "dark_background", "#111111", "#eeeeee")]:
        with plt.style.context(style), mpl.rc_context({**figure_style(),
                "axes.facecolor": bg, "figure.facecolor": bg, "savefig.facecolor": bg}):
            sod_profiles(out, theme, ink)
            godunov_flux_sketches(out, theme, ink)
            naive_shock_movie(out, theme, runs["burgers"])
            characteristic_spacing(out, theme, ink)
            riemann_initial_data(out, theme, ink)
            sketches(out, theme, ink)
            for problem, data in runs.items():
                movie(out, theme, ink, problem, data)


if __name__ == "__main__":
    main()
