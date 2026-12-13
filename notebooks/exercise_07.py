# %% [markdown]
# ---
# title: Directional dependence in straight-plume transport
# subtitle: Exercise 7 — theory and code lab
# jupyter: python3
# execute:
#   eval: false
# ---
#
# ## Learning objectives
#
# This exercise builds on the cell-centered finite-volume method in [Lecture 7](lecture_07.qmd).
#
# - We calculate cell volumes and outward face area vectors from vertex coordinates.
# - We derive and implement conservative convective face fluxes using upwind interpolation, linear interpolation, and a 50:50 blend.
# - We use the locations of upstream cell centers to predict how the flow direction affects crosswind spreading.
# - We compare plume contours, crosswind variance, and relative error across three meshes and use the recorded extrema to identify violations of the scalar bounds.
#
# ## Plume transport on the unit square
#
# This exercise examines how the direction of convection affects the shape of a plume in a finite-volume simulation. The plume initially has a Gaussian concentration profile centered at $\mathbf x_0=(0.38,0.38)$ on the unit square. In each simulation, a uniform flow carries the plume at unit speed in one of three directions. The velocity makes an angle of $0^\circ$, $22.5^\circ$, or $45^\circ$ with the positive $x$-axis.
#
# Since the model has no physical diffusion, the exact plume retains its width and peak concentration as its center moves with velocity $\mathbf u$. The following equation gives the exact concentration at position $\mathbf x$ and time $t$.
#
# $$
# \varphi(\mathbf x,t)=\exp\!\left[-\frac{|\mathbf x-\mathbf x_0-t\mathbf u|^2}{2\sigma^2}\right],
# \qquad \sigma=0.065 .
# $$
#
# ```{=html}
# <div id="exact-plume-animation" class="cfd-animation">
# <video class="light-content" width="100%" controls autoplay loop muted playsinline aria-label="Exact plume at three convection angles over the simulated time interval"><source src="media/fv-exact-plume-light.mp4" type="video/mp4"></video>
# <video class="dark-content" width="100%" controls autoplay loop muted playsinline aria-label="Exact plume at three convection angles over the simulated time interval"><source src="media/fv-exact-plume-dark.mp4" type="video/mp4"></video>
# </div>
# ```
#
# The animation shows the exact solution for all three directions. In each panel, the dotted line marks the path of the plume center, which travels a distance of $0.20$ on the unit square. The clock displays the dimensionless time $tU/L$. The numerical simulations reach $tU/L=0.20$ after 200 time steps of size $0.001$. Consecutive animation frames are separated by two time steps, and the full sequence plays in about five seconds.
#
# ## Part 1 — Theory
#
#
# ### Task 1 — Cell and face geometry
#
# For counterclockwise triangle vertices $A,B,C$, how do the edge vectors $B-A$ and $C-A$ determine the cell volume at unit depth? Which rotation of $B-A$ gives the outward area vector? What are the volume and the three outward area vectors for $A=(0,0)$, $B=(2,0)$, $C=(0,1)$? How does summing triangle-fan areas extend the volume calculation to a polygon?
#
# ![](media/fv-task-geometry-light.svg){.light-content width=95% fig-alt="Geometry sketch for the theory question."}
# ![](media/fv-task-geometry-dark.svg){.dark-content width=95% fig-alt="Geometry sketch for the theory question."}
#
# The blue arrows show the edges from $A$ to $B$ and from $A$ to $C$. The orange arrow gives the outward direction on edge $AB$. Each dashed segment in the polygon joins the interior point to a vertex.
#
#
# ### Task 2 — Face interpolation
#
# Dividing the lecture’s scalar transport balance by the constant density gives a transport equation per unit density. In this exercise the outward volume flow rate is $F_f=\mathbf u\cdot\mathbf S_f$. What is the convective flux $F_f\varphi_f$ for each sign of $F_f$ under upwinding? For linear interpolation, the fractional distance from $P$ to the intersection of the center line with the face plane is $\lambda_f$. What weights on $\varphi_P$ and $\varphi_N$ reproduce a linear variation along that line? How does the neighbour enter the same flux in its balance?
#
# ![](media/fv-task-face-light.svg){.light-content width=95% fig-alt="Face sketch for the theory question."}
# ![](media/fv-task-face-dark.svg){.dark-content width=95% fig-alt="Face sketch for the theory question."}
#
# The stored values $\varphi_P$ and $\varphi_N$ approximate volume averages in the owner and neighbour cells. The reconstructed value $\varphi_f$ approximates the face average used in the convective flux. Here the center line meets the face at its center. The fraction $\lambda_f$ measures the distance from $P$ to that intersection relative to the full center spacing $d$.
#
#
# ### Task 3 — Blended convection
#
# A fixed blend takes equal parts of the linear and upwind fluxes. What coefficients multiply $\varphi_P$ and $\varphi_N$ for each sign of $F_f$? How do they simplify when $\lambda_f=1/2$?
#
# ### Task 4 — A prediction for upwind convection
#
# A cell on a uniform square mesh receives scalar through its inflow faces. How does the flow direction affect which cell values enter its upwind update?
#
#
# ![](media/fv-task-upstream-light.svg){.light-content width=95% fig-alt="Upstream sketch for the theory question."}
# ![](media/fv-task-upstream-dark.svg){.dark-content width=95% fig-alt="Upstream sketch for the theory question."}
#
# The dots mark cell centers. Each dashed line is the streamline through $P$, and its arrow gives the flow direction.
#
# a. **Horizontal flow.** For $u_x>0$ and $u_y=0$, which face is an inflow face? Which neighbouring cell supplies its scalar value?
# b. **Horizontal streamline.** Where is that neighbour's center relative to the streamline through the current cell center?
# c. **Diagonal flow.** For $u_x=u_y>0$, which two faces are inflow faces? Which neighbours supply their scalar values?
# d. **Diagonal streamline.** Where do those two neighbour centers lie relative to the diagonal streamline through the current cell center?
# e. **Prediction.** On the flank of the plume, concentration changes across streamlines. At which heading would upwinding mix values from different streamlines? What does that suggest about spreading perpendicular to the flow?
#
# ## Part 2 — Code lab
#
# ### Step 1 — Implement the geometry and face flux
#
# The <a href="exercise_07.py?download=1" download>Python skeleton</a> and <a href="plume_transport.py?download=1" download>supplied driver</a> belong in the same folder. The three functions below operate on arrays. Each FV cell is divided into triangles for integration. The driver supplies connectivity, scalar initialization and time integration.

# %%
import argparse

import numpy as np
from plume_transport import ANGLES, RESOLUTION, SCHEMES, geometry, plot_run, run


def cell_volume(vertices):
    """Compute the volume of each triangle at unit depth.

    Parameters
    ----------
    vertices : ndarray, shape (n_triangles, 3, 2)
        Each row contains the counterclockwise vertices A, B and C of one
        triangle. The last axis holds the x and y coordinates.

    Returns
    -------
    ndarray, shape (n_triangles,)
        One volume per triangle, equal to its area times unit depth.

    NumPy hint: vertices[:, 0, :] selects vertex A of every triangle.
    """
    raise NotImplementedError("Task 1: triangle volumes")


def face_vector(a, b):
    """Compute one outward face area vector per directed edge at unit depth.

    Parameters
    ----------
    a, b : ndarray, each of shape (n_faces, 2)
        Start and end coordinates of each edge in (x, y) order. The edges
        follow the counterclockwise boundary of the owner cell.

    Returns
    -------
    ndarray, shape (n_faces, 2)
        Each row contains the x and y components of the outward area vector.
        Its magnitude equals the edge length times unit depth.

    NumPy hint: np.column_stack combines two component arrays into rows
    of (x, y) vectors.
    """
    raise NotImplementedError("Task 1: outward area vectors")


def flux(flow, owner, neighbour, weight, scheme):
    """Compute the signed convective transport rate across each internal face.

    Parameters
    ----------
    flow : ndarray, shape (n_faces,)
        Signed volume flow rate F_f. Positive flow goes from P to N.
    owner, neighbour : ndarray of shape (n_faces,) or scalar
        Scalar cell averages phi_P and phi_N on the two sides of each face.
        A scalar supplies the same value to every face in the call.
    weight : ndarray of shape (n_faces,) or scalar
        Geometric interpolation fraction lambda_f, measured from P toward N.
        Zero selects P and one selects N in linear interpolation.
    scheme : str
        "upwind", "linear", or "blend". The blend gives equal weight to the
        upwind and linear face values.

    Returns
    -------
    ndarray, shape (n_faces,)
        Signed flux F_f * phi_f, oriented out of the owner cell.

    NumPy hint: np.where(condition, x, y) selects values face by face.
    NumPy broadcasting allows the same expression to work with scalar
    inputs in check() and with face arrays in a simulation.
    """
    raise NotImplementedError("Tasks 2 and 3: upwind, blended and linear interpolation")


# %% [markdown]
# ### Step 2 — Check the implementation
#
# The supplied checks use the triangle from Task 1 and both flow directions from Tasks 2 and 3.

# %%
def check():
    """Check all three functions on one triangle and two opposite flow rates."""
    vertices = np.array([[[0.,0.], [2.,0.], [0.,1.]]])
    np.testing.assert_allclose(cell_volume(vertices), [1.])
    sides = face_vector(vertices[0], np.roll(vertices[0], -1, axis=0))
    np.testing.assert_allclose(sides, [[0,-2], [1,2], [-1,0]])
    np.testing.assert_allclose(np.linalg.norm(sides, axis=1), [2,np.sqrt(5),1])
    flow = np.array([2.,-2.])
    np.testing.assert_allclose(flux(flow, 3., 5., 0.25, "upwind"), [6,-10])
    np.testing.assert_allclose(flux(flow, 3., 5., 0.25, "blend"), [6.5,-8.5])
    np.testing.assert_allclose(flux(flow, 3., 5., 0.25, "linear"), [7,-7])


# %% [markdown]
# ### Step 3 — Compare the runs {#comparing-the-runs}
#
# ![](media/fv-exercise-mesh-light.svg){.light-content width=100% fig-alt="Cartesian, triangular and polygonal meshes on the same unit square."}
# ![](media/fv-exercise-mesh-dark.svg){.dark-content width=100% fig-alt="Cartesian, triangular and polygonal meshes on the same unit square."}
#
# The completed skeleton runs with <code>python exercise_07.py</code>. For each mesh family the geometry stays fixed between headings and schemes. All 27 cases at the single nominal spacing $h/L=1/32$ use the same explicit three-stage, third-order SSP Runge–Kutta method and $\Delta t=0.001$. For every scheme, the known translated plume supplies FV inlet values. The FV outlet uses the adjacent cell value. The driver initializes the Gaussian plume on each mesh.
#
# ::: {.callout-note collapse="true"}
# ## Optional reading — How the plume is initialized
#
# The initial value in each cell approximates the following volume average.
#
# $$
# \varphi_P^0=\frac{1}{V_P}\int_{V_P}\varphi(\mathbf x,0)\,\mathrm dV.
# $$
#
# The dotted initial circle is the exact $\varphi=0.20$ contour of a smooth Gaussian. At $t=0$ the Gaussian fills the square, with a peak of one at $(0.38,0.38)$ and a continuous decay in every direction. Samples inside and outside the circle both receive values.
#
# | Mesh | How the driver obtains each initial value |
# |:---|:---|
# | Cartesian FV | The stored value approximates the average over the whole square cell. Its integral uses four triangles. |
# | Triangular FV | The stored value approximates the average over the whole triangular cell. The same integration routine uses three subtriangles. |
# | Polygonal FV | The stored value approximates the average over the actual polygon, with one integration triangle per edge. |
#
# For every FV cell the integration triangles join the arithmetic mean of its vertices to the two endpoints of each edge. A mapped $6\times6$ Gauss rule integrates the Gaussian on each triangle. The driver sums those integrals and divides by the total cell area (unit depth). Consequently, a cell straddling the circle receives an average of values on both sides. All headings and schemes on a given mesh start from the same discrete field.
#
# :::
#
# ### Individual experiments
#
# The following command opens a plot of one experiment after the three student functions pass their checks.
#
# ```bash
# python exercise_07.py --mesh Cartesian --scheme upwind --angle 0 --plot
# ```
#
# The settings are independent. Mesh choices are `Cartesian`, `Triangles` and `Polygons`. The available schemes are `upwind`, `blend` and `linear`, and the three angles are `0`, `22.5` and `45` degrees. Omitting a selector runs all its choices and prints one row per experiment. The optional `--resolution 16` repeats a comparison on a coarser mesh; the main comparison uses the default 32. The plot option displays one fully selected experiment.
#
# ### What does the driver measure?
#
# Crosswind refers to the direction perpendicular to the velocity. For a heading $\theta$, the unit crosswind vector is $\mathbf n_\perp=(-\sin\theta,\cos\theta)$. The signed crosswind distance of sample $P$ from the exact final center $\mathbf x_c$ is $s_P=(\mathbf x_P-\mathbf x_c)\cdot\mathbf n_\perp$. At $0^\circ$ this is simply $y_P-y_c$. At $45^\circ$ the crosswind direction points towards the upper left. All samples over the square contribute.
#
# ![](media/fv-crosswind-light.svg){.light-content width=58% fig-alt="Crosswind distance from sample P to the streamline through the exact final center."}
# ![](media/fv-crosswind-dark.svg){.dark-content width=58% fig-alt="Crosswind distance from sample P to the streamline through the exact final center."}
#
# With scalar weights $m_P=V_P\varphi_P$, the transverse mean and variance are
#
# $$
# \bar s=\frac{\sum_P m_P s_P}{\sum_P m_P},\qquad
# \sigma_\perp^2=\frac{\sum_P m_P(s_P-\bar s)^2}{\sum_P m_P}.
# $$
#
# The reported `excess_var` subtracts the variance of the exact final field represented on the same mesh from the numerical final variance. A positive value indicates extra crosswind spreading for a nonnegative plume. Negative concentrations give signed weights, so the relative absolute error (`rel_L1`) helps interpret oscillatory solutions.
#
# The columns `final_min` and `final_max` give the smallest and largest cell averages at $tU/L=0.20$. The driver also records `run_min` and `run_max` over all stored values at initialization and after every completed time step. A minimum below zero or a maximum above one identifies a violation of the analytical bounds. These extrema may occur before the final field shown in the plot. All diagnostics are supplied.
#
# ### Observations and interpretation
#
# 1. **What is visible?** For Cartesian upwind at each heading, how does the solid numerical contour compare with the dashed exact final circle? In which direction does it elongate? Does a nearly circular contour necessarily have the correct width?
# 2. **What explains the shape?** How does the measured crosswind variance change with heading? Which upstream cells supply scalar at each heading, and where do their centers lie relative to the streamline?
# 3. **What changes with the scheme?** On the same mesh and heading, how do blending and linear interpolation change spreading, oscillations and relative error? How do the final minimum and maximum change across the three schemes? Which final fields leave $[0,1]$? Where do the whole-run extrema reveal a stronger or earlier violation? Can a small crosswind variance error coexist with a visibly distorted plume?
# 4. **What changes with the mesh?** At comparable element counts and spacings, which triangular or polygonal cases show directional dependence? Which conclusions apply only to these particular meshes? An optional second run at resolution 16 shows how one selected comparison changes with spacing.

# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Straight-plume convection experiments")
    kinds = ("Cartesian", "Triangles", "Polygons")
    parser.add_argument("--mesh", choices=kinds)
    parser.add_argument("--scheme", choices=SCHEMES)
    parser.add_argument("--angle", type=float, choices=ANGLES)
    parser.add_argument("--resolution", type=int, default=RESOLUTION)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.resolution < 3:
        parser.error("Resolution must be at least 3.")
    if args.plot and (args.mesh is None or args.scheme is None or args.angle is None):
        parser.error("--plot requires --mesh, --scheme and --angle.")
    check()
    print("level mesh scheme angle elements values h_area mean_d excess_var rel_L1 run_min run_max final_min final_max")
    level = args.resolution
    for kind in ([args.mesh] if args.mesh else kinds):
        mesh = geometry(kind, level, cell_volume, face_vector)
        for scheme in ([args.scheme] if args.scheme else SCHEMES):
            for angle in ([args.angle] if args.angle is not None else ANGLES):
                result = run(mesh, angle, scheme, flux)
                print(level, kind, scheme, angle, result["elements"], result["values"],
                      *(f"{result[k]:.6g}" for k in
                        ("h_area", "spacing", "spread", "error", "low", "high", "final_min", "final_max")))
                if args.plot:
                    plot_run(result, mesh, angle, scheme)
