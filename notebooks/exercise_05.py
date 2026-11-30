# %% [markdown]
# ---
# title: Solving Sod’s shock tube
# subtitle: Exercise 5 — theory and code lab
# jupyter: python3
# execute:
#   eval: false
# ---
#
# ## Learning objectives
#
# [Lecture 5](lecture_05.py) used the Rusanov flux to compute the shock-tube profiles. How does that single vector formula update density, momentum, and energy? We work through one face and one time step by hand. After completing the exercise, we should be able to:
#
# - Recover velocity and pressure from the conserved cell averages.
# - Calculate the three Rusanov flux components at the diaphragm and update the adjacent cells.
# - Implement the face flux and cell update, and identify the three waves in the resulting profiles.
#
# ## Part 1 — Theory
#
# ### Task 1 — From the gas state to the physical flux
#
# Each cell stores $\mathbf U=(\rho,m,E)^T$, where $m=\rho v$ is momentum per volume and $E=p/(\gamma-1)+\rho v^2/2$ is total energy per volume. Here $\gamma=1.4$. Given these stored quantities, we recover $v=m/\rho$, $p=(\gamma-1)(E-mv/2)$ and the sound speed $c=\sqrt{\gamma p/\rho}$.
#
# At the diaphragm the initial primitive states $(\rho,v,p)$ are $(1,0,1)$ on the left and $(0.125,0,0.1)$ on the right. What does each cell store? Both velocities vanish, so the kinetic energy is zero. This gives $\mathbf U_L=(1,0,2.5)^T$ and $\mathbf U_R=(0.125,0,0.25)^T$.
#
# The physical flux is $\mathbf f(\mathbf U)=(m,mv+p,v(E+p))^T$. Which component remains when the gas is at rest? As a checkpoint, the left and right momentum fluxes are $1$ and $0.1$.
#
# ### Task 2 — One numerical flux for the shared face
#
# At face $x_{i+1/2}$, the left and right inputs are the numerical cell averages $\mathbf U_L=\mathbf U_i^n$ and $\mathbf U_R=\mathbf U_{i+1}^n$. The Rusanov flux from the lecture is
#
# $$
# \mathbf F=\tfrac12\big[\mathbf f(\mathbf U_L)+\mathbf f(\mathbf U_R)
# -\alpha(\mathbf U_R-\mathbf U_L)\big],\qquad
# \alpha=\max(|v_L|+c_L,|v_R|+c_R).
# $$
#
# For mass, the physical flux is momentum and the jump is in density. Applying the same substitution to momentum and energy gives
#
# $$
# \begin{aligned}
# F_\rho &= [m_L+m_R-\alpha(\rho_R-\rho_L)]/2,\\
# F_m &= [(m_Lv_L+p_L)+(m_Rv_R+p_R)-\alpha(m_R-m_L)]/2,\\
# F_E &= [v_L(E_L+p_L)+v_R(E_R+p_R)-\alpha(E_R-E_L)]/2.
# \end{aligned}
# $$
#
# What values do these expressions give at the initial diaphragm? First, the larger sound speed is $\alpha=\sqrt{1.4}$. Next, the jump in density is $-0.875$, the jump in momentum is zero, and the jump in energy is $-2.25$. Thus $F_\rho=0.875\alpha/2$. The other two rows give $F_m=0.55$ and $F_E=2.25\alpha/2$. Which term produces the initial numerical mass flux even though both physical mass fluxes vanish?
#
# ### Task 3 — From face fluxes to cell values
#
# For each component $k\in\{\rho,m,E\}$ the update is
#
# $$
# U_{k,i}^{n+1}=U_{k,i}^n+\frac{\Delta t}{\Delta x}
# (F_{k,i-1/2}^n-F_{k,i+1/2}^n).
# $$
#
# For the cell immediately left of the diaphragm the incoming flux is $(0,1,0)^T$ because its left neighbor has the same state. Its outgoing flux is the diaphragm flux from Task 2. With $\Delta t/\Delta x=0.1$, its new momentum is $0+0.1(1-0.55)=0.045$. What are its new density and energy? For the cell immediately right of the diaphragm, which flux is incoming and which is outgoing? Its new momentum should also be $0.045$. Where does the momentum gained by this pair of cells come from?
#
# ## Part 2 — Code lab
#
# The grid, initial conditions, boundary treatment, and time loop are supplied below. The two missing calculations are the face flux from Task 2 and the cell update from Task 3. The <a href="exercise_05.py?download=1" download>Python skeleton</a> can be saved in the course’s `exercises/` directory and run from the Python environment used in Exercise 1.
#
# ### Step 1 — Implement one face at a time
#
# In `rusanov`, each row represents one face. The arrays with suffixes `l` and `r` already contain the quantities on its two sides. What are the three columns of the returned array? The diaphragm test below checks both their values and their order.

# %%
import numpy as np
import matplotlib.pyplot as plt

gamma = 1.4
left = (1.0, 0.0, 1.0)
right = (0.125, 0.0, 0.1)


def conserved(rho, v, p):
    return np.column_stack((rho, rho*v, p/(gamma-1) + rho*v**2/2))


def primitive(U):
    rho, m, E = U.T
    v = m/rho
    p = (gamma-1)*(E-m*v/2)
    return rho, v, p


def rusanov(U_l, U_r):
    rho_l, m_l, E_l = U_l.T
    rho_r, m_r, E_r = U_r.T
    _, v_l, p_l = primitive(U_l)
    _, v_r, p_r = primitive(U_r)
    c_l = np.sqrt(gamma*p_l/rho_l)
    c_r = np.sqrt(gamma*p_r/rho_r)
    # TODO: compute alpha with np.maximum, then the three component fluxes.
    # Return np.column_stack((mass_flux, momentum_flux, energy_flux)).
    raise NotImplementedError("Face flux from theory Task 2")


def advance(U, faces, dt_dx):
    # faces[:-1] are the left faces and faces[1:] are the right faces.
    # TODO: return the updated cell averages from theory Task 3.
    raise NotImplementedError("Cell balance from theory Task 3")


# %% [markdown]
# ### Step 2 — Check a single update
#
# The test uses two adjacent cells and the same time-step ratio as the hand calculation. It can be run as soon as both functions are complete.

# %%
def check_first_step():
    U = np.vstack((conserved(*left), conserved(*right)))
    extended = np.pad(U, ((1, 1), (0, 0)), mode="edge")
    faces = rusanov(extended[:-1], extended[1:])
    speed = np.sqrt(1.4)
    np.testing.assert_allclose(faces[1], [0.875*speed/2, 0.55, 2.25*speed/2])
    updated = advance(U, faces, 0.1)
    expected = np.array([[0.94823430, 0.045, 2.36688820],
                         [0.17676570, 0.045, 0.38311180]])
    np.testing.assert_allclose(updated, expected, atol=1e-8)
    return updated


# %% [markdown]
# ### Step 3 — Solve the shock tube
#
# The diaphragm is at a face of a 200-cell grid on $[-0.5,0.5]$. At each time step one ghost cell copies the nearest interior state at either end. The time step uses a Courant number of $0.8$ and shortens the last step to end at $t=0.2$, before the waves reach the boundaries. After the single-step test passes, the same two functions advance the whole tube. How does the smooth expansion on the left appear in all three profiles? On the right, the exact contact is near $x=0.1855$ and the shock near $x=0.3504$. Which profiles change across each location, and how does numerical diffusion affect the comparison with [Lecture 5](lecture_05.py#the-rusanov-flux-and-the-numerical-solution)?

# %%
def solve():
    n = 200
    dx = 1/n
    x = -0.5 + (np.arange(n)+0.5)*dx
    U = conserved(*np.where(x[:, None] < 0, left, right).T)
    t = 0.0
    while t < 0.2:
        rho, v, p = primitive(U)
        speed = np.max(np.abs(v) + np.sqrt(gamma*p/rho))
        dt = min(0.8*dx/speed, 0.2-t)
        extended = np.pad(U, ((1, 1), (0, 0)), mode="edge")
        faces = rusanov(extended[:-1], extended[1:])
        U = advance(U, faces, dt/dx)
        t += dt
    return x, primitive(U)


if __name__ == "__main__":
    print(check_first_step())
    x, profiles = solve()
    fig, axes = plt.subplots(3, 1, sharex=True, constrained_layout=True)
    for ax, field, label in zip(axes, profiles, ("Density", "Velocity", "Pressure")):
        ax.plot(x, field)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Position")
    plt.show()
