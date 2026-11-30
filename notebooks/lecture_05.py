# %% [markdown]
# ---
# title: Finite difference methods for conservation laws
# subtitle: Lecture 5
# bibliography: ../references.bib
# jupyter: python3
# ---
#

# %% [markdown]
# ## Learning objectives
#
# After this lecture, we will be able to:
#
# - Use characteristics to distinguish a Burgers shock from a rarefaction and calculate the shock speed from the Rankine–Hugoniot condition $s[u]=[f]$.
# - Use the integral balance to explain why a bounded nodal upwind scheme can give the wrong shock speed.
# - Derive the conservative update from a space–time cell balance and distinguish nodal values, spatial cell averages, and time-averaged face fluxes.
# - Show how shared face fluxes cancel when cells are combined and explain what consistency and local Lipschitz continuity require of a numerical flux.
# - Determine the Godunov flux by sampling the Burgers Riemann solution at a face, including when a rarefaction spans both positive and negative wave speeds.
# - Derive the upwind flux for a linear system by filtering characteristic variables by wave direction, and explain how Roe’s linearization extends this construction to Euler.
# - Apply the Rusanov flux to the conserved variables of the one-dimensional Euler equations and identify the rarefaction, contact discontinuity, and shock in the density, velocity, and pressure profiles of Sod’s shock tube.
#
# ## Sod’s shock tube
#
# This lecture addresses two distinct challenges in developing numerical methods for partial differential equations: accounting for nonlinearity in the equations and resolving discontinuities in their solutions. Sod’s shock tube brings both together in a simple one-dimensional problem whose solution contains a smooth rarefaction, a contact discontinuity, and a shock, making it a useful test case for developing and evaluating numerical methods.
#
# A diaphragm at $x=0$ separates two regions of the same ideal gas, both initially at rest. We use nondimensional variables and $\gamma=1.4$. The initial pressure and density are higher on the left.
#
# | Initial state | Pressure $p$ | Density $\rho$ | Velocity $v$ |
# |:--|--:|--:|--:|
# | Left, $x<0$ | $1$ | $1$ | $0$ |
# | Right, $x>0$ | $0.1$ | $0.125$ | $0$ |
#
# When we remove the diaphragm at $t=0$, the pressure difference accelerates gas to the right. For $t>0$, three waves spread from the initial interface. A **rarefaction** travels into the high-pressure gas on the left. Gas expands and accelerates to the right even as the fan travels left. A **shock** travels into the low-pressure gas on the right, compressing it and setting it in motion. Between these waves, a **contact discontinuity** moves with the gas and separates material that originated on opposite sides of the diaphragm.
#
# <video class="light-content" controls loop playsinline preload="metadata" width="100%" aria-label="Synthetic schlieren view of the Sod shock tube showing the rarefaction, contact discontinuity, and shock."><source src="media/cl-sod-schlieren-light.mp4" type="video/mp4"></video>
# <video class="dark-content" controls loop playsinline preload="metadata" width="100%" aria-label="Synthetic schlieren view of the Sod shock tube showing the rarefaction, contact discontinuity, and shock."><source src="media/cl-sod-schlieren-dark.mp4" type="video/mp4"></video>
#
# The synthetic schlieren animation shows the axial density gradient. The rarefaction spreads into a broad band, while the contact and shock move to the right at different speeds.
#
# How can a numerical method predict where the shock will be at a given time? The Euler equations governing the gas are nonlinear: wave speeds depend on the local state. At a shock the classical spatial derivatives are undefined, yet mass, momentum, and energy must still balance across the moving front. That balance determines its speed. We begin with the Burgers equation, where a single conserved quantity lets us see how the choice of numerical flux affects the motion of a shock.
#
# ## How fast should a jump travel?
#
# In [Lecture 4](lecture_04.py), we tested difference stencils by inserting smooth solutions and tracking errors under refinement. For a nonlinear transport equation, even initially smooth data can develop a discontinuity. Burgers’ model lets us follow how this happens.
#
# In his study of fluid motion, @bateman1915fluids considered the viscous equation
#
# $$
# \frac{\partial u}{\partial t}+u\frac{\partial u}{\partial x}
# =\nu\frac{\partial^2 u}{\partial x^2},
# $$
#
# where $\nu$ is the kinematic viscosity. Burgers later used it as a one-dimensional model to investigate how energy is transferred and dissipated in turbulence [@burgers1939examples; @burgers1948model]. The velocity $u$ advects itself, so faster fluid can overtake slower fluid and steepen a velocity gradient. Viscosity smooths that gradient and dissipates kinetic energy. We now set $\nu=0$ to study how this steepening can produce a shock.
#
# The **inviscid Burgers equation** is a conservation law for a scalar $u$, with flux $f(u)=u^2/2$,
#
# $$
# \frac{\partial u}{\partial t}+\frac{\partial f(u)}{\partial x}=0.
# $$
#
# Where $u$ is smooth, we can write the equation in **quasilinear form**. At fixed $t$, the flux depends on $x$ through the composition $x\mapsto u(x,t)\mapsto f(u(x,t))$. Both functions are differentiable there, so the chain rule gives
#
# $$
# \frac{\partial f(u(x,t))}{\partial x}
# = f'(u(x,t))\frac{\partial u}{\partial x}
# = u(x,t)\frac{\partial u}{\partial x},
# $$
#
# because $f(u)=u^2/2$ and hence $f'(u)=u$. Substitution into the conservation law gives
#
# $$
# \frac{\partial u}{\partial t}+u\frac{\partial u}{\partial x}=0.
# $$
#
# We call this equation quasilinear because the first derivatives enter linearly, while the coefficient of the spatial derivative depends on $u$ itself. At a shock, $u$ jumps and its classical spatial derivative is undefined there, so this pointwise chain-rule argument applies only in the smooth regions.
#
# In $u(x,t)$, lowercase $x$ denotes a position on the spatial axis. To follow a moving point, we label it by its starting position $\xi$ and write its current position as $X(\xi,t)$, with $X(\xi,0)=\xi$. Along its path, $x=X(\xi,t)$, so the velocity observed there is $u(X(\xi,t),t)$. Holding the label $\xi$ fixed, the chain rule gives
#
# $$
# \frac{\mathrm d}{\mathrm dt}u(X(\xi,t),t)
# =\frac{\partial u}{\partial t}(X(\xi,t),t)
# +\frac{\partial X}{\partial t}(\xi,t)\,\frac{\partial u}{\partial x}(X(\xi,t),t).
# $$
#
# For a **characteristic**, the point moves at the local wave speed, so $\partial X/\partial t=u(X(\xi,t),t)$. With this choice the right-hand side is $\partial_t u+u\,\partial_x u$ evaluated on the path. The smooth inviscid Burgers equation makes this sum zero. The velocity along the path therefore keeps its initial value $u_0(\xi)=u(\xi,0)$.
#
# The path now satisfies $\partial X/\partial t=u_0(\xi)$. Since $\xi$ is fixed, this speed is constant in time. Integrating from the starting position $X(\xi,0)=\xi$ gives the straight-line characteristic
#
# $$
# X(\xi,t)=\xi+t\,u_0(\xi).
# $$
#
# Given a starting point $\xi$, this formula tells us where the characteristic goes. Given an observation position $x$, we use it in reverse: while the solution is smooth, solving $X(\xi,t)=x$ identifies the characteristic that reaches $x$, and hence the velocity $u(x,t)=u_0(\xi)$.
#
# How far apart are two characteristics that started a small distance $\Delta\xi$ apart? To first order, their separation at time $t$ is $(\partial X/\partial\xi)\Delta\xi$. Differentiating the position formula at fixed $t$ gives
#
# $$
# \frac{\partial X}{\partial\xi}=1+t\,u_0'(\xi).
# $$
#
# Initially this factor is one. Wherever $u_0'(\xi)<0$, the characteristic on the left moves faster than its neighbor on the right, so their spacing shrinks. As long as the factor is positive, the inverse function theorem gives a smooth local inverse. The first zero marks the loss of this **smooth inverse**. To see the consequence for the wave, we differentiate $u(X(\xi,t),t)=u_0(\xi)$ with respect to $\xi$:
#
# $$
# \frac{\partial u}{\partial x}(X(\xi,t),t)
# =\frac{u_0'(\xi)}{1+t\,u_0'(\xi)}.
# $$
#
# If the most negative initial slope is $m=\min_\xi u_0'(\xi)<0$, the denominator first vanishes at $t_*=-1/m$. The spatial slope there tends to $-\infty$ as $t$ approaches $t_*$ from below. At that instant the position map can still be one-to-one. What fails first is the differentiable recovery of the starting point.
#
# ![Initial velocity versus starting position above the corresponding characteristic paths. The paths meet at time one for decreasing velocity and spread apart for increasing velocity.](media/cl-smooth-spacing-light.svg){.light-content width=100%}
# ![Initial velocity versus starting position above the corresponding characteristic paths. The paths meet at time one for decreasing velocity and spread apart for increasing velocity.](media/cl-smooth-spacing-dark.svg){.dark-content width=100%}
#
# Each column pairs an initial velocity profile with the characteristic paths it produces. The circle and square mark the starting labels $\xi=-1/2$ and $\xi=1/2$. Their heights in the upper panel give the speeds $u_0(\xi)$ carried by the corresponding paths below. For these linear profiles the spacing relation is exact: $\Delta x(t)=(1+t\,u_0'(\xi))\Delta\xi$.
#
# On the left, $u_0'=-1$: the left point moves right at speed $1/2$ and the right point moves left at speed $1/2$. At $t_*=1$ they meet at $x=0$. In this particular example **every** label maps to $X(\xi,1)=0$, so the meeting point has no unique starting label. On the right, $u_0'=1$: at $t=1$ the spacing has doubled, and each position still determines a unique starting label.
#
# A **Riemann problem** starts with a jump already present. At $t=0$ we prescribe a constant velocity $u_L$ for $x<0$ and another constant velocity $u_R$ for $x>0$.
#
# ![Initial velocity profiles with a downward step from one to minus one half for shock data and an upward step between the reversed states for rarefaction data.](media/cl-riemann-data-light.svg){.light-content width=100%}
# ![Initial velocity profiles with a downward step from one to minus one half for shock data and an upward step between the reversed states for rarefaction data.](media/cl-riemann-data-dark.svg){.dark-content width=100%}
#
# Both panels show velocity against position at $t=0$. The open circles give the two one-sided values at $x=0$; the value assigned at that single point does not affect the integral balance. We now follow these same two initial profiles in the space–time plane. For $u_L>u_R$ the characteristics run into a **shock**. For $u_L<u_R$ they leave a gap, filled by a continuous **rarefaction fan**. Equal states simply persist.
#
# ![Burgers characteristic lines entering a shock and spreading into a rarefaction fan.](media/cl-characteristics-light.svg){.light-content width=100%}
# ![Burgers characteristic lines entering a shock and spreading into a rarefaction fan.](media/cl-characteristics-dark.svg){.dark-content width=100%}
#
# The sketch uses $(u_L,u_R)=(1,-1/2)$ on the left and the reversed pair on the right. Time increases upwards. Each line in the fan carries a different value of $u$.
#
# How fast does the shock in the left panel travel? On a fixed interval $[a,b]$, the integral $Q(t)=\int_a^b u(x,t)\,\mathrm{d}x$ measures the total amount of the conserved quantity in that interval. To find how fast it changes, we first assume that $u$ is smooth and integrate the conservation law in space. Since the endpoints are fixed, we can differentiate under the integral sign. The conservation law then replaces the time derivative of $u$ by the negative spatial derivative of its flux:
#
# $$
# \begin{aligned}
# \frac{\mathrm{d}Q}{\mathrm{d}t}
# &=\int_a^b \frac{\partial u}{\partial t}\,\mathrm{d}x
# =-\int_a^b \frac{\partial f(u(x,t))}{\partial x}\,\mathrm{d}x\\
# &=-\bigl(f(u(b,t))-f(u(a,t))\bigr)
# =f(u(a,t))-f(u(b,t)).
# \end{aligned}
# $$
#
# The second line follows from the fundamental theorem of calculus. Positive flux points to the right, so it enters at $a$ and leaves at $b$. If the left flux exceeds the right flux, the interval gains exactly the difference per unit time. This balance also makes sense when a shock lies inside the interval: we can still measure the stored amount and the two boundary fluxes. It is this integral balance that we retain for discontinuous solutions.
#
# At time $t$, the shock lies at $X(t)$ inside this interval. The left state occupies a length $X(t)-a$ and the right state a length $b-X(t)$. Thus $Q(t)=u_L(X(t)-a)+u_R(b-X(t))$. Differentiating gives $\mathrm{d}Q/\mathrm{d}t=(u_L-u_R)X'(t)$. Equating this rate to the boundary flux difference and writing $s=X'(t)$ for the shock speed gives the **Rankine–Hugoniot condition**. Written out in terms of the two states, it reads
#
# $$
# s(u_R-u_L)=f(u_R)-f(u_L).
# $$
#
# The square brackets in the compact form $s[u]=[f]$ denote a **jump across the shock**. For any quantity $g$, we define $[g]=g_R-g_L$: we take the value immediately to the right of the shock and subtract the value immediately to its left, at the same instant. Thus $[u]=u_R-u_L$. For $[f]=f(u_R)-f(u_L)$, we first evaluate the flux on each side and then take the difference.
#
# For the Burgers flux $f(u)=u^2/2$ and distinct states, the difference of squares gives
#
# $$
# s=\frac{[f]}{[u]}=\frac{u_R^2-u_L^2}{2(u_R-u_L)}=\frac{u_R+u_L}{2}.
# $$
#
# In the shock sketch, $[u]=-1/2-1=-3/2$ and $[f]=1/8-1/2=-3/8$. Their ratio gives $s=1/4$, so the shock travels to the right.
#
# ::: {.callout-note collapse="true" title="Optional derivation — weak solutions, shock speed, and the rarefaction fan"}
# In this derivation we write $\partial_t u$ for $\partial u/\partial t$ and $\partial_{xx}u$ for $\partial^2 u/\partial x^2$. We take a smooth test function $\phi(x,t)$ with compact support in space and time, which may be nonzero at $t=0$. Multiplication by $\phi$ and integration by parts in space and time transfer both derivatives to $\phi$. For initial data $u_0$ we obtain
#
# $$
# \int_0^\infty\!\!\int_{\mathbb R}
# \bigl(u\,\partial_t\phi+f(u)\,\partial_x\phi\bigr)\,\mathrm dx\,\mathrm dt
# +\int_{\mathbb R}u_0(x)\phi(x,0)\,\mathrm dx=0.
# $$
#
# We call a locally bounded $u$ satisfying this identity for every such $\phi$ a **weak solution**. To see what the identity requires at a moving jump $x=X(t)$, we write $u=u_L+[u]H(x-X(t))$, with the step function $H$ and jump convention $[g]=g_R-g_L$. Likewise $f(u)=f_L+[f]H(x-X(t))$. In the distributional derivative, the moving step contributes $-X'(t)[u]\delta(x-X(t))$ to $u_t$, while the flux derivative contributes $[f]\delta(x-X(t))$. The coefficient of the delta must vanish for arbitrary $\phi$ at the jump. This recovers the same jump condition $s[u]=[f]$.
#
# The jump balance alone also admits an expansion shock when $u_L<u_R$. To select the physical solution we can add a small positive viscosity $\nu \partial_{xx}u$ on the right and take $\nu\to0^+$. For convex Burgers flux the resulting entropy condition selects compressive shocks, with characteristics entering from both sides, $u_L>s>u_R$. One way to see the sign is to use the convex entropy $\eta=u^2/2$ and its flux $q=u^3/3$. Viscosity gives $\partial_t\eta+\partial_x q=\nu\partial_{xx}\eta-\nu (\partial_x u)^2$, leading to $\partial_t\eta+\partial_x q\le0$ in the limit. At a Burgers jump the delta coefficient is $[q]-s[\eta]=(u_R-u_L)^3/12$, which excludes the expansion shock.
#
# For expanding data the initial step has no length scale. With $\zeta=x/t$ and $u(x,t)=U(\zeta)$ at $t>0$, substitution on a smooth interval gives $(U-\zeta)U'=0$. Thus a smooth piece is either constant or has $U=\zeta$. Matching continuously to the two constant states places the edges at their characteristic speeds,
#
# $$
# U(\zeta)=
# \begin{cases}
# u_L,&\zeta\le u_L,\\
# \zeta,&u_L<\zeta<u_R,\\
# u_R,&\zeta\ge u_R .
# \end{cases}
# $$
#
# Each ray $x=\zeta t$ in the fan carries the state that travels at exactly that speed.
# :::
#

# %% [markdown]
# ## Naïve upwinding gives the wrong shock speed
#
# The shock in this example [@leveque1992] has initial states $u_L=1.2$ for $x<0$ and $u_R=0.4$ for $x>0$. Both states are positive. The Rankine–Hugoniot condition gives $s=(1.2+0.4)/2=0.8$, so the exact shock reaches $x=0.8$ at $t=1$.
#
# What happens if we discretize the quasilinear form directly? We write $u_i^n\approx u(x_i,t^n)$ and $\lambda=\Delta t/\Delta x$. Every node sees a positive velocity, so forward Euler with a backward spatial difference gives
#
# $$
# u_i^{n+1}=u_i^n-\lambda u_i^n(u_i^n-u_{i-1}^n)
# =(1-\lambda u_i^n)u_i^n+\lambda u_i^n u_{i-1}^n.
# $$
#
# Under $\lambda\max_i u_i^n\le 1$, the weights are nonnegative and sum to one. Every updated value therefore stays between $0.4$ and $1.2$. Does that guarantee the correct shock speed?
#
# We already know what the exact shock does in one time step. It travels a distance $s\Delta t=0.8\Delta t$ to the right. Over that strip, the velocity rises from $0.4$ to $1.2$. On any fixed interval containing the moving shock, the area under the exact profile therefore increases by the height of the jump times the distance traveled:
#
# $$
# \Delta Q=(u_L-u_R)s\Delta t=(1.2-0.4)(0.8\Delta t)=0.64\Delta t.
# $$
#
# How much area does the nodal update add? Initially the jump lies halfway between nodes $i$ and $i+1$. Only node $i+1$ has a different left neighbor, so only its value changes. The stencil uses the velocity at that node, $u_{i+1}^0=0.4$, and gives
#
# $$
# u_{i+1}^1-u_{i+1}^0=\frac{\Delta t}{\Delta x}\,0.4(1.2-0.4).
# $$
#
# To measure area from the nodal values, we use the midpoint sum $Q_h^n=\Delta x\sum_j u_j^n$ over the same interval, with endpoints halfway between nodes. The one rectangle that changes has width $\Delta x$. Multiplying its change in height by that width gives $\Delta Q_h=0.32\Delta t$, only half the exact gain. For a sharp jump of height $0.8$, this much area would correspond to an advance of $0.32\Delta t/0.8=0.4\Delta t$. The comparison measures the area of the numerical transition even when it has spread across several nodes.
#
# <video class="light-content" controls loop playsinline preload="metadata" width="100%" aria-label="Naïve upwind solution and exact shock from time zero to one."><source src="media/cl-naive-shock-light.mp4" type="video/mp4"></video>
# <video class="dark-content" controls loop playsinline preload="metadata" width="100%" aria-label="Naïve upwind solution and exact shock from time zero to one."><source src="media/cl-naive-shock-dark.mp4" type="video/mp4"></video>
#
# After the first step, several nodes contribute to the change in area. The first-step factor of one half therefore does not predict a constant speed for the numerical front.
#
# In the animation ($\Delta x=0.01$, $\Delta t=0.005$), the accumulated deficit is visible as a lag: by $t=1$ the midpoint of the numerical transition is near $x=0.69$, while the exact shock is at $x=0.8$. The width of the transition shows the smearing. Its displacement from the exact front shows the propagation error.
#
# For a shock with $u_L>0>u_R$, the same nodal upwind rule can even pin the jump. The last positive node looks left and the first negative node looks right. With a step between the nodes, both see zero difference and the numerical jump stays fixed. For the earlier states $1$ and $-1/2$, the exact shock moves right at $s=1/4$.
#

# %% [markdown]
# ## From the space–time balance to a conservative difference
#
# We surround $x_i$ by the cell $I_i=[x_{i-1/2},x_{i+1/2}]$ of width $\Delta x$ and follow it for one step. Integrating the conservation law over $I_i\times[t^n,t^{n+1}]$ gives the exact identity
#
# $$
# \int_{x_{i-1/2}}^{x_{i+1/2}}u(x,t^{n+1})\,\mathrm dx-\int_{x_{i-1/2}}^{x_{i+1/2}}u(x,t^n)\,\mathrm dx
# =\int_{t^n}^{t^{n+1}}\!\!
# \left[f(u(x_{i-1/2},t))-f(u(x_{i+1/2},t))\right]\,\mathrm dt .
# $$
#
# ![Space–time cell with positive flux arrows entering on the left face and leaving on the right face.](media/cl-balance-light.svg){.light-content width=100%}
# ![Space–time cell with positive flux arrows entering on the left face and leaving on the right face.](media/cl-balance-dark.svg){.dark-content width=100%}
#
# The horizontal edges carry the stored amount at two instants. The vertical edges carry the flux throughout the step. This distinction gives us three different quantities.
#
# | Quantity | Definition | What it measures |
# |:--|:--|:--|
# | Nodal sample | $u(x_i,t^n)$ | One point at one instant |
# | Spatial cell average | $\bar u_i^n=(1/\Delta x)\int_{x_{i-1/2}}^{x_{i+1/2}}u(x,t^n)\,\mathrm dx$ | Amount stored per unit width |
# | Temporal face average | $\bar f_{i+1/2}^n=(1/\Delta t)\int_{t^n}^{t^{n+1}} f(u(x_{i+1/2},t))\,\mathrm dt$ | Transport rate through one fixed face over the step |
#
# For a twice continuously differentiable profile a midpoint sample and its cell average differ by $O(\Delta x^2)$. In a cell cut by a shock the average mixes the two states in proportion to the lengths they occupy. It can differ from either point value by order one. Similarly, for nonlinear $f$, averaging the flux and evaluating the flux of a time-averaged state generally give different answers.
#
# Dividing the exact identity by $\Delta x$ yields $\bar u_i^{n+1}=\bar u_i^n-\lambda(\bar f_{i+1/2}^n-\bar f_{i-1/2}^n)$. Here $u(x,t^n)$ is the exact solution at each position. Averaging that field between the two cell faces gives the exact number $\bar u_i^n$. The solver stores one number $U_i^n$ per cell to approximate this average, so $U_i^n\approx\bar u_i^n$. For example, if the shock separates $u_L=1.2$ in the left quarter of a cell from $u_R=0.4$ in the remaining three quarters, then $u(x_i,t^n)=0.4$ at the center, while $\bar u_i^n=(1/4)(1.2)+(3/4)(0.4)=0.6$. The value the solver aims to reproduce in this cell is $0.6$.
#
# We can initialize $U_i^0=\bar u_i^0$ by averaging the prescribed initial data. To advance one step, we also need the flux through each face. At the fixed face $x_{i+1/2}$, the physical flux $f(u(x_{i+1/2},t))$ can vary during the step. Its exact time average is $\bar f_{i+1/2}^n$. We approximate it from the two neighboring cell values using a **numerical flux** $F$. The two approximations are
#
# $$
# U_i^n\approx\bar u_i^n,\qquad
# F_{i+1/2}^n=F(U_i^n,U_{i+1}^n)\approx\bar f_{i+1/2}^n.
# $$
#
# The cell value approximates an average in space at a fixed time. The second approximates an average in time at a fixed position, so $\Delta t\,F_{i+1/2}^n$ estimates the total amount transported through that face during the step. Using these face fluxes in the cell balance gives
#
# $$
# U_i^{n+1}=U_i^n-\frac{\Delta t}{\Delta x}(F_{i+1/2}^n-F_{i-1/2}^n).
# $$
#
# The spatial operator has the form of a finite difference of face fluxes. The cell-balance derivation gives its unknowns a finite-volume interpretation. Summing over cells $i=j,\ldots,k$ makes each interior face appear once with each sign,
#
# $$
# \Delta x\sum_{i=j}^k(U_i^{n+1}-U_i^n)=\Delta t(F_{j-1/2}^n-F_{k+1/2}^n).
# $$
#
# This cancellation is algebraic and holds even at a shock. It depends on using the **same flux** for both cells. We also require **consistency**, $F(v,v)=f(v)$, so uniform data give the correct physical transport through each face.
#
# Consistency tells us what happens when the two cell values agree. In a computation the values on either side of a face generally differ, and both contain discretization error. If we perturb those values slightly, how much can the computed flux change? This is where we use a **smoothness criterion for the numerical flux**. It concerns the function $F$ of the two input states, even when the solution $u(x,t)$ itself contains a shock.
#
# For example, when both Burgers states are positive, all waves at the face travel to the right, so the upwind flux uses the left state: $F(a,b)=a^2/2$. If the left value changes from $a$ to $c$ while the right value stays fixed, the flux changes by
#
# $$
# |F(a,b)-F(c,b)|=\frac{|a+c|}{2}\,|a-c|\le M|a-c|,
# \qquad 0<a,c\le M.
# $$
#
# Thus an error of at most $\varepsilon$ in the left state changes the flux by at most $M\varepsilon$. The bound depends on the velocity range we consider. Allowing both inputs to vary gives the general criterion, called **local Lipschitz continuity**: on each bounded range of states there is a finite constant $L$ such that
#
# $$
# |F(a,b)-F(c,d)|\le L\bigl(|a-c|+|b-d|\bigr).
# $$
#
# Here $(a,b)$ and $(c,d)$ are two possible pairs of left and right values at the **same face**. The inequality bounds how strongly the flux can amplify a change in those inputs. “Smoothness” in this sense allows corners: for example, $z\mapsto |z|$ has a corner at zero but satisfies $\bigl||z|-|w|\bigr|\le |z-w|$. A numerical flux can likewise switch formulas as the wave direction changes and still satisfy the bound.
#
# Consistency fixes the numerical flux for equal states: $F(a,a)=f(a)$. When neighboring cells hold different values, we still need a rule for computing their shared flux.
#

# %% [markdown]
# ## The Godunov flux for the Burgers equation
#
# To advance cell $i$, the conservative update needs the time-averaged flux through its right face $x_{i+1/2}$. At time $t^n$, our piecewise-constant approximation has value $U_L=U_i^n$ immediately to the left of that face and $U_R=U_{i+1}^n$ immediately to its right. This is the same initial jump we studied earlier, now placed at a cell face. Godunov’s method solves this local Riemann problem and uses the physical flux $f(u)=u^2/2$ at the face as the shared numerical flux $F(U_L,U_R)$.
#
# To find that flux, we follow the solution at the **fixed face** while the waves move away from their starting point. The Riemann solution depends on the ratio $\zeta=(x-x_{i+1/2})/(t-t^n)$. At the face the numerator is zero, so every instant $t>t^n$ samples the same ray, $\zeta=0$. The local Riemann flux there is constant in time and therefore equals its own time average.
#
# When $U_L>U_R$, a shock forms and travels at speed $s=(U_L+U_R)/2$. If it moves right, the face lies behind the shock in state $U_L$. If it moves left, the face lies in state $U_R$. The table gives the corresponding fluxes, including the stationary case.
#
# | Shock speed | State at the fixed face for $t>t^n$ | Conservative upwind flux |
# |:--|:--|:--|
# | $s>0$ | The shock moves right and leaves $U_L$ at the face. | $f(U_L)$ |
# | $s<0$ | The shock moves left and leaves $U_R$ at the face. | $f(U_R)$ |
# | $s=0$ | Both traces meet at a stationary shock. Rankine–Hugoniot gives $f(U_L)=f(U_R)$. | Either trace gives the same flux. |
#
# ![A shock moves to the right of the fixed face, where the left state selects the maximum Burgers flux.](media/cl-godunov-shock-light.svg){.light-content width=100%}
# ![A shock moves to the right of the fixed face, where the left state selects the maximum Burgers flux.](media/cl-godunov-shock-dark.svg){.dark-content width=100%}
#
# For $U_L=1.2$ and $U_R=0.4$, the shock is at $\zeta=s=0.8$. At the dashed face line $\zeta=0$, the orange marker lies on the left plateau. The right panel follows that same state to the flux curve: $F_G=f(1.2)=0.72$, the maximum on $[0.4,1.2]$.
#
# For the positive-state example, the shared face carries $f(1.2)=0.72$, and the next face carries $f(0.4)=0.08$. The first cell to the right gains $0.64\lambda$ in its average on the first step, exactly the gain required by the integral balance.
#
# For a rarefaction ($U_L<U_R$) the fan spans rays from $\zeta=U_L$ to $\zeta=U_R$, with state $u=\zeta$ inside it. If $U_L\ge0$, the entire fan goes right and the face sees $U_L$. If $U_R\le0$, the fan goes left and the face sees $U_R$. When $U_L<0<U_R$, the fan straddles the face. Its sonic state at $x_{i+1/2}$ is zero and the flux is zero.
#
# ![A rarefaction spans the fixed face, where the interior state zero selects the minimum Burgers flux.](media/cl-godunov-rarefaction-light.svg){.light-content width=100%}
# ![A rarefaction spans the fixed face, where the interior state zero selects the minimum Burgers flux.](media/cl-godunov-rarefaction-dark.svg){.dark-content width=100%}
#
# For $U_L=-0.5$ and $U_R=1$, the dashed face line cuts the interior of the fan. The orange marker gives $u=0$ there. On the flux curve this state lies between the two endpoints and gives the minimum, $F_G=f(0)=0$.
#
# Together with the shock branch these cases give the **Godunov flux** for Burgers,
#
# $$
# F_G(U_L,U_R)=
# \begin{cases}
# \min_{U_L\le v\le U_R} f(v), & U_L\le U_R,\\
# \max_{U_R\le v\le U_L} f(v), & U_L>U_R .
# \end{cases}
# $$
#
# The maximum for a shock is attained at an endpoint because $f$ is convex. The minimum for an expanding pair may lie inside the interval. For instance, reversing the states to $(-1/2,1)$ puts the minimum at zero. Choosing an endpoint by the arithmetic mean speed would miss the sonic state.
#
# <video class="light-content" controls loop playsinline preload="metadata" width="100%" aria-label="Nodal upwind and Godunov solutions compared with the moving exact Burgers shock."><source src="media/cl-burgers-light.mp4" type="video/mp4"></video>
# <video class="dark-content" controls loop playsinline preload="metadata" width="100%" aria-label="Nodal upwind and Godunov solutions compared with the moving exact Burgers shock."><source src="media/cl-burgers-dark.mp4" type="video/mp4"></video>
#
# The animation revisits the positive-state shock on 300 cells spanning $[-1,2]$, with $\Delta x=0.01$ and maximum Courant number $0.6$. At $t=1$ the nodal upwind front lags behind the exact jump at $x=0.8$. Godunov spreads the jump over several cells while preserving the required integral gain of $0.64$.
#

# %% [markdown]
# ## From one conserved quantity to three
#
# In one-dimensional inviscid gas dynamics the same cell must account for mass, momentum, and total energy. For density $\rho$, velocity $v$, pressure $p$, and total energy per unit volume $E$, the ideal-gas Euler equations read
#
# $$
# \partial_t\mathbf U+\partial_x\mathbf f(\mathbf U)=0,\qquad
# \mathbf U=\begin{pmatrix}\rho\\ \rho v\\ E\end{pmatrix},\qquad
# \mathbf f(\mathbf U)=\begin{pmatrix}\rho v\\ \rho v^2+p\\ (E+p)v\end{pmatrix},
# \qquad E=\frac{p}{\gamma-1}+\frac12\rho v^2.
# $$
#
# The flux entries describe mass transport, momentum transport including the pressure force, and energy transport including pressure work. Integrating each row over the same space–time cell gives the previous balance component by component. With $\mathbf U_i^n$ now a vector of conserved cell averages, both cells adjacent to a face use a single vector $\mathbf F_{i+1/2}^n$. Subtracting the right flux from the left flux updates all three stored amounts. We recover $v$ and $p$ from the updated conserved variables.
#
# ### Wave speeds and profiles in Sod’s shock tube
#
# Each wave in the [opening shock-tube animation](#sods-shock-tube) traces a path in the space–time diagram below. The slopes distinguish the faster shock from the contact moving with the gas.
#
# ![Exact Sod wave speeds in the space–time plane, showing the left rarefaction, rightward contact, and leading shock.](media/cl-sod-waves-light.svg){.light-content width=100%}
# ![Exact Sod wave speeds in the space–time plane, showing the left rarefaction, rightward contact, and leading shock.](media/cl-sod-waves-dark.svg){.dark-content width=100%}
#
# A horizontal cut through this wave diagram gives the profiles at one instant. The solid curves below show the profiles at that time. **Pressure** decreases smoothly through the fan, stays level across the contact, and drops abruptly at the shock to the undisturbed right-hand value. **Density** also falls through the fan and at the shock, but it has an additional jump at the contact. **Velocity** rises through the fan, stays constant across the contact, and returns to zero ahead of the shock.
#
# ![Initial and later pressure, density, and velocity profiles in Sod’s tube. Only density jumps at the contact, while all three quantities jump at the shock.](media/cl-sod-profiles-light.svg){.light-content width=100%}
# ![Initial and later pressure, density, and velocity profiles in Sod’s tube. Only density jumps at the contact, while all three quantities jump at the shock.](media/cl-sod-profiles-dark.svg){.dark-content width=100%}
#
# ### The exact Riemann solution for a linear system
#
# At a cell face, which information reaches us from the left and which from the right? We first address this question for a system with linear flux $\mathbf f(\mathbf U)=\mathbf A\mathbf U$. Its **flux Jacobian** has entries $A_{jk}=\partial f_j/\partial U_k$. Here $\mathbf A$ is constant, so the conservation law becomes $\partial_t\mathbf U+\mathbf A\partial_x\mathbf U=\mathbf 0$. The initial jump from $\mathbf U_L$ to $\mathbf U_R$ lies at $x=0$.
#
# For the hyperbolic systems discussed in [Lecture 2](lecture_02.py), the Jacobian has real eigenvalues $\lambda_j$ and a complete set of right eigenvectors $\mathbf r_j$. With these eigenvectors as columns of $\mathbf R$, we have
#
# $$
# \mathbf A\mathbf r_j=\lambda_j\mathbf r_j,\qquad
# \mathbf A=\mathbf R\boldsymbol\Lambda\mathbf R^{-1},\qquad
# \boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_m).
# $$
#
# Multiplying the equation by $\mathbf R^{-1}$ transforms the conserved variables into **characteristic variables** $\mathbf w=\mathbf R^{-1}\mathbf U$. Since $\mathbf R^{-1}$ is constant, it passes inside both derivatives. The diagonal matrix then gives one independent transport equation per component,
#
# $$
# \partial_t\mathbf w+\boldsymbol\Lambda\partial_x\mathbf w=\mathbf 0,
# \qquad \partial_t w_j+\lambda_j\partial_x w_j=0.
# $$
#
# The characteristic through $(x,t)$ carries the value of $w_j$ from $x-\lambda_jt$ at time zero. We write $\mathbf w_L=\mathbf R^{-1}\mathbf U_L$ and $\mathbf w_R=\mathbf R^{-1}\mathbf U_R$. For $t>0$ the exact solution away from each wave is
#
# $$
# w_j(x,t)=
# \begin{cases}
# w_{L,j}, & x/t<\lambda_j,\\
# w_{R,j}, & x/t>\lambda_j,
# \end{cases}
# \qquad \mathbf U(x,t)=\mathbf R\mathbf w(x,t).
# $$
#
# ### From characteristic speeds to the upwind flux
#
# At the fixed face $x=0$, the foot of the characteristic is $-\lambda_jt$. A positive speed therefore brings $w_{L,j}$ to the face, and a negative speed brings $w_{R,j}$. We collect these choices in a diagonal **filter matrix** $\mathbf P=\operatorname{diag}(P_{11},\ldots,P_{mm})$, with $P_{jj}=1$ if $\lambda_j>0$ and $P_{jj}=0$ otherwise. The complementary filter $\mathbf I-\mathbf P$ selects the remaining components. The characteristic state used for the flux is
#
# $$
# \mathbf w_{\mathrm{face}}=\mathbf P\mathbf w_L+(\mathbf I-\mathbf P)\mathbf w_R.
# $$
#
# For example, with $\lambda_1<0<\lambda_2$ the face takes $w_{R,1}$ and $w_{L,2}$. For a stationary wave either trace gives the same flux because its contribution is multiplied by $\lambda_j=0$.
#
# Transforming back and evaluating the physical flux gives $\mathbf F=\mathbf A\mathbf R\mathbf w_{\mathrm{face}}=\mathbf R\boldsymbol\Lambda\mathbf w_{\mathrm{face}}$. We define $\mathbf A^\pm=\mathbf R\boldsymbol\Lambda^\pm\mathbf R^{-1}$, where $\boldsymbol\Lambda^+=\boldsymbol\Lambda\mathbf P$ contains the positive speeds and $\boldsymbol\Lambda^-=\boldsymbol\Lambda(\mathbf I-\mathbf P)$ contains the negative speeds with their signs. Substitution gives the **exact linear upwind flux**
#
# $$
# \boxed{\mathbf F_{i+1/2}^n=\mathbf A^+\mathbf U_i^n+\mathbf A^-\mathbf U_{i+1}^n.}
# $$
#
# This is the shared flux in the conservative cell update. When wave speeds have both signs, each neighboring cell supplies a different part of the flux.
#
# ### The exact Euler Riemann solution
#
# For Euler the flux Jacobian $\mathbf A(\mathbf U)=\partial\mathbf f/\partial\mathbf U$ depends on the local density, momentum, and energy. Its eigenbasis changes with the state, so one constant transformation cannot decouple the full nonlinear Riemann problem. How do we find the plateau values and wave positions for Sod’s initial data? For Burgers, a pair of scalar states gave one shock or one fan. The Euler system has three characteristic speeds, $v-c$, $v$, and $v+c$, where $c=\sqrt{\gamma p/\rho}$ is the local sound speed. Each acoustic family can produce a shock or a rarefaction, and the middle family carries the contact. For Sod’s data we therefore have **two intermediate states**, one on either side of the contact. They share a pressure $p_*$ and a velocity $v_*$, but their densities can differ.
#
# For a trial pressure $p_*$, the left isentropic expansion gives one prediction for the gas velocity behind the fan. The right shock gives another, through the mass, momentum, and energy jump conditions $s[\mathbf U]=[\mathbf f]$. We choose the pressure for which these velocities agree. This scalar nonlinear solve gives $p_*\approx0.3031$ and $v_*\approx0.9275$. The pressure lies between the two initial pressures, consistent with expansion on the left and compression on the right. The densities obtained from the two wave relations are about $0.4263$ and $0.2656$, respectively. This explains the jump in just one of the three profiles at the contact.
#
# The resulting waves have fixed speeds in the similarity coordinate $x/t$. For instance, at $t=0.2$ the contact is at $x=v_*t\approx0.1855$ and the shock is farther ahead at $x\approx0.3504$. To use this solution in an **exact Godunov flux**, we sample the local Riemann solution at the fixed cell face and evaluate its vector flux. At the initial diaphragm the sampled state is the left intermediate state: the tail of the fan has moved left and the contact has moved right. In a computation, we would have to determine the wave pattern and intermediate states anew for each distinct pair of face states at each step.
#
# ### Roe’s approximate Riemann solver
#
# To reuse the linear upwind construction for Euler, we need a constant matrix for each local Riemann problem. Roe chooses a matrix $\widetilde{\mathbf A}(\mathbf U_L,\mathbf U_R)$ that reproduces the **flux jump** across the face,
#
# $$
# \widetilde{\mathbf A}(\mathbf U_R-\mathbf U_L)
# =\mathbf f(\mathbf U_R)-\mathbf f(\mathbf U_L).
# $$
#
# For identical states it reduces to the physical flux Jacobian. For an ideal gas, its eigenvectors and speeds are evaluated using Roe averages of the velocity and total enthalpy $H=(E+p)/\rho$. For either $q=v$ or $q=H$, the average is
#
# $$
# \widetilde q=\frac{\sqrt{\rho_L}\,q_L+\sqrt{\rho_R}\,q_R}{\sqrt{\rho_L}+\sqrt{\rho_R}},
# \qquad \widetilde c=\sqrt{(\gamma-1)(\widetilde H-\tfrac12\widetilde v^2)}.
# $$
#
# The three speeds are now fixed at $\widetilde v-\widetilde c$, $\widetilde v$, and $\widetilde v+\widetilde c$. Applying the same sign filter as above gives $\widetilde{\mathbf A}^\pm$. Starting from the left physical flux, only left-moving waves cross back over the face. Adding their contribution gives the **Roe flux**,
#
# $$
# \mathbf F_{\mathrm{Roe}}
# =\mathbf f(\mathbf U_L)+\widetilde{\mathbf A}^-(\mathbf U_R-\mathbf U_L)
# =\tfrac12\bigl(\mathbf f(\mathbf U_L)+\mathbf f(\mathbf U_R)\bigr)
# -\tfrac12|\widetilde{\mathbf A}|(\mathbf U_R-\mathbf U_L),
# $$
#
# where $|\widetilde{\mathbf A}|=\widetilde{\mathbf A}^+-\widetilde{\mathbf A}^-$. The second expression follows from the flux-jump identity. Each characteristic jump is weighted by the magnitude of its own speed. In Sod’s problem the exact left rarefaction spans a range of speeds, while the linearized solver represents that family by a single wave.
#
# ### The Rusanov flux and the numerical solution
#
# The **Rusanov flux** (local Lax–Friedrichs) replaces Roe’s matrix of speed magnitudes $|\widetilde{\mathbf A}|$ by $\alpha\mathbf I$, so all characteristic jumps receive the same weight. It uses the two neighboring states and an estimate of the fastest signal speed at the face. This avoids solving the nonlinear pressure equation at every face. For the ideal gas the face flux is
#
# $$
# \mathbf F(\mathbf U_L,\mathbf U_R)
# =\tfrac12\bigl(\mathbf f(\mathbf U_L)+\mathbf f(\mathbf U_R)\bigr)
# -\tfrac12\alpha(\mathbf U_R-\mathbf U_L),\qquad
# \alpha=\max(|v_L|+c_L,\ |v_R|+c_R),\quad c=\sqrt{\gamma p/\rho}.
# $$
#
# The first term averages the two physical fluxes. The second damps the jump in conserved variables using the speed estimate $\alpha$. We use forward Euler on 200 uniform cells spanning $[-0.5,0.5]$, copy the end states into ghost cells, and choose $\Delta t\le0.8\Delta x/\max_i(|v_i|+c_i)$.
#
# <video class="light-content" controls loop playsinline preload="metadata" width="100%" aria-label="Numerical and exact density, velocity, and pressure for the Sod shock tube."><source src="media/cl-sod-light.mp4" type="video/mp4"></video>
# <video class="dark-content" controls loop playsinline preload="metadata" width="100%" aria-label="Numerical and exact density, velocity, and pressure for the Sod shock tube."><source src="media/cl-sod-dark.mp4" type="video/mp4"></video>
#
# The solid curves show the numerical solution and the dashed curves show the exact reference up to $t=0.2$. At the contact, density jumps while pressure and velocity remain continuous in the exact solution. Rusanov spreads the density jump over several cells because it applies acoustic-scale diffusion even to a wave moving at the material velocity. In [Exercise 5](exercise_05.py), we calculate the three components of this flux at the diaphragm and use them to advance the two adjacent cells before solving the full tube.
#

# %% [markdown]
# ## References
#
# ::: {#refs}
# :::
