"""Corner-flow solver shared by Lecture 6 and Exercise 6."""
import numpy as np


def first_order_value(nearest, next_nearest):
    """Boundary value for a first-order homogeneous Neumann condition."""
    return nearest


def solve(upwind, n=25, dt=0.01, steps=300, stride=5, peclet=400,
          boundary_value=None):
    """Dimensionless corner flow, with inlet ramp time 0.25."""
    if boundary_value is None:
        boundary_value = first_order_value
    x = np.linspace(0, 1, n)
    h = x[1]
    d = dt / (peclet * h**2)
    cx = x[None, 1:-1] * dt/h
    cy = x[1:-1, None] * dt/h
    if upwind:
        left, right = -d-cx, -d
        below, above = -d, -d-cy
        diagonal = 1+4*d+cx+cy
    else:
        left, right = -d-cx/2, -d+cx/2
        below, above = -d+cy/2, -d-cy/2
        diagonal = 1+4*d

    field = np.zeros((n, n))
    frames = [field.copy()]
    inlet = np.where(x <= 0.5, np.sin(2*np.pi*x)**2, 0.0)
    for step in range(1, steps+1):
        previous = field[1:-1, 1:-1].copy()
        field[-1] = -np.expm1(-step*dt/0.25) * inlet
        # Jacobi iterations solve the implicit five-point system at this time.
        for iteration in range(500):
            neighbors = (left*field[1:-1, :-2] + right*field[1:-1, 2:]
                         + below*field[:-2, 1:-1] + above*field[2:, 1:-1])
            residual = previous - diagonal*field[1:-1, 1:-1] - neighbors
            if np.max(np.abs(residual)) < 1e-12:
                break
            field[1:-1, 1:-1] += residual/diagonal
            field[1:-1, 0] = boundary_value(field[1:-1, 1], field[1:-1, 2])
            field[1:-1, -1] = boundary_value(field[1:-1, -2], field[1:-1, -3])
            field[0] = boundary_value(field[1], field[2])
        else:
            raise RuntimeError(f"Implicit solve failed at step {step}")
        if step % stride == 0:
            frames.append(field.copy())
    return np.arange(len(frames))*dt*stride, np.array(frames)
