# %% [markdown]
# ---
# title: Boundary accuracy in a corner flow
# subtitle: Exercise 6 — theory and code lab
# jupyter: python3
# execute:
#   eval: false
# ---
#
# ## Learning objectives
#
# [Lecture 6](lecture_06.qmd) used second-order central differences in the interior and a two-point approximation of the normal derivative at the boundary. How does changing the boundary formula affect the matrix and the computed scalar? After completing the exercise, we should be able to:
#
# - Derive a second-order approximation to the outward normal derivative and assemble its boundary row.
# - Implement the boundary formula and compare its effect on the time-dependent field and the final midheight profile.
#
# ## Part 1 — Theory
#
# ### Task 1 — Deriving a second-order Neumann condition
#
# At the right edge $x_I=L$, with $I=N_x-1$, the outward normal points in the positive $x$ direction. The prescribed condition is $\partial_x\varphi=h$. The corner-flow outlet has $h=0$. All values in this task are at time $t^{n+1}$ and on the same line $j$. We suppress the common time superscript while deriving the spatial stencil.
#
# 1. **Identify the error in the original condition.** What does the two-point approximation $(\varphi_{I,j}-\varphi_{I-1,j})/\Delta x=h$ imply when $h=0$? Expand $\varphi_{I-1,j}$ about $x_I$ through the quadratic term. Which derivative determines the leading error in the approximation of $h$?
# 2. **Determine three weights.** Seek an approximation $(\alpha \varphi_{I,j}+\beta \varphi_{I-1,j}+\gamma \varphi_{I-2,j})/\Delta x$ to the same outward derivative. Expand $\varphi_{I-1,j}$ and $\varphi_{I-2,j}$ about $x_I$ through the cubic term. What equations must the weights satisfy to cancel the constant, reproduce the first derivative, and cancel the second derivative? Solve these three equations. How does the remaining error scale with $\Delta x$?
# 3. **Translate the stencil into a boundary row.** With global index $k=I+N_x j$, which columns correspond to $\varphi_{I,j},\varphi_{I-1,j},\varphi_{I-2,j}$? Multiply the derivative equation by $2\Delta x$ and give the three matrix entries and the right-hand side for general $h$. As a check, the entries should sum to zero. Repeat the column mapping for a noncorner node on the left edge and on the bottom edge. A useful convention is to count inward from the boundary on every edge; the derivative being prescribed always points outward. On the bottom edge, what is the stride between columns? If all boundary nodes remain in the system, does that bottom row still fit the lecture’s [block tridiagonal pattern](lecture_06.qmd#tridiagonal-structure)?
# 4. **Eliminate a boundary value.** The adjacent interior equation at $(I-1,j)$ contains $A_{I,j}\varphi_{I,j}$. Solve your boundary equation for $\varphi_{I,j}$ and substitute it into this term. How do the diagonal coefficient, the coefficient of $\varphi_{I-2,j}$, and the right-hand side change? Which changes survive for $h=0$? This expression for $\varphi_{I,j}$ is the basis of the code lab.
#
# ## Part 2 — Code lab
#
# The <a href="exercise_06.py?download=1" download>Python skeleton</a> and the <a href="corner_flow.py?download=1" download>shared corner-flow solver</a> belong in the same folder, such as the course’s <code>exercises/</code> directory. Both runs use central convection, central diffusion, and backward Euler on the lecture’s $25\times25$ grid with $UL/\Gamma=400$ and $\Delta t\,U/L=0.01$. The only missing calculation is the boundary formula from Task 1.
#
# ### Step 1 — Implement the boundary value
#
# The two arguments contain scalar values one and two grid spacings inward from each boundary node. Which combination gives the boundary value for $h=0$? The solver applies the function on the left and right edges first, then across the bottom edge. The prescribed inlet sets both top corners.

# %%
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from corner_flow import first_order_value, solve


def second_order_value(nearest, next_nearest):
    """Return the boundary value for zero outward derivative (Task 1)."""
    raise NotImplementedError("Implement the three-point boundary formula.")

# %% [markdown]
# ### Step 2 — Check the formula
#
# A constant profile and a quadratic profile provide two checks: both have zero derivative at the wall. In units of grid spacing, the quadratic is $2+z^2$, where $z$ is inward distance from the wall. What values should the formula recover at $z=0$ from the samples at $z=1,2$?

# %%
def check_boundary_value():
    # A constant and a quadratic in distance from the wall both have zero
    # derivative at the wall. Their exact wall values here are 1 and 2.
    np.testing.assert_allclose(second_order_value(np.array([1., 3.]),
                                                 np.array([1., 6.])), [1., 2.])

# %% [markdown]
# ### Step 3 — Compare the two boundary treatments
#
# Running the completed skeleton with <code>python exercise_06.py</code> opens the synchronized animation and the final profile in a graphical Python environment. Where do the fields separate during the simulation? At $tU/L=3$, compare the two ends of the $y/L=0.5$ profile and its peak. Where is the largest absolute change, and how large is it in units of $\varphi_{\mathrm{ref}}$? How do the boundary formulas explain the shapes of the end segments? All three Neumann edges change together in this comparison.

# %%
def compare():
    n = 25
    x = np.linspace(0, 1, n)
    times, first = solve(upwind=False, n=n, boundary_value=first_order_value)
    _, second = solve(upwind=False, n=n, boundary_value=second_order_value)
    fig, axes = plt.subplots(1, 2, layout="constrained", sharey=True)
    meshes = []
    for ax, title, data in zip(axes, ("First-order boundary", "Second-order boundary"),
                                (first, second)):
        mesh = ax.pcolormesh(x, x, data[0], shading="nearest", cmap="viridis",
                             vmin=min(0., first.min(), second.min()),
                             vmax=max(1., first.max(), second.max()))
        meshes.append(mesh)
        ax.set(title=title, xlabel="$x/L$", aspect="equal", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel("$y/L$")
    fig.colorbar(meshes[0], ax=axes, label=r"$\varphi/\varphi_{\rm ref}$")
    stamp = fig.suptitle("")

    def update(frame):
        for mesh, data in zip(meshes, (first, second)):
            mesh.set_array(data[frame].ravel())
        stamp.set_text(f"$tU/L={times[frame]:.2f}$")

    movie = FuncAnimation(fig, update, frames=len(times), interval=110)
    profile_fig, ax = plt.subplots(layout="constrained")
    j = n // 2
    for data, label, style in [(first, "First-order boundary", "-o"),
                               (second, "Second-order boundary", "--x")]:
        ax.plot(x, data[-1, j], style, markersize=4, label=label)
    ax.set(xlabel="$x/L$", ylabel=r"$\varphi/\varphi_{\rm ref}$",
           title=f"$y/L=0.5$, $tU/L={times[-1]:.1f}$")
    ax.legend()
    delta = second[-1, j] - first[-1, j]
    k = np.argmax(abs(delta))
    print(f"Largest absolute profile change: {abs(delta[k]):.5f} at x/L={x[k]:.3f}")
    print(f"Signed differences: left {delta[0]:+.5f}, outlet {delta[-1]:+.5f}")
    plt.show()
    return movie


if __name__ == "__main__":
    check_boundary_value()
    compare()
