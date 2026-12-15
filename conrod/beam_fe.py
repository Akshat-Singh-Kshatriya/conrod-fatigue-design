"""1-D Euler-Bernoulli beam finite elements, written from scratch.

Used for connecting-rod "whipping": the transverse inertia of the rod gives a
triangular load (0 at the small end, w0 at the big end) on a beam pinned at
both ends. The closed-form answer is known, so the solver can be validated and
its mesh convergence shown.
"""
import numpy as np


def element_stiffness(EI, L):
    return EI / L ** 3 * np.array([
        [12, 6 * L, -12, 6 * L],
        [6 * L, 4 * L ** 2, -6 * L, 2 * L ** 2],
        [-12, -6 * L, 12, -6 * L],
        [6 * L, 2 * L ** 2, -6 * L, 4 * L ** 2],
    ])


def element_load_linear(q1, q2, L):
    """Consistent nodal loads for a load varying linearly from q1 to q2 (N/m)."""
    return np.array([
        L * (7 * q1 + 3 * q2) / 20,
        L ** 2 * (3 * q1 + 2 * q2) / 60,
        L * (3 * q1 + 7 * q2) / 20,
        -L ** 2 * (2 * q1 + 3 * q2) / 60,
    ])


def solve_pinned_beam_triangular(L, EI, w0, n_el):
    """Pinned-pinned beam under a triangular load q(x) = w0 * x / L.

    Returns dict with node positions, deflections, bending moment at the nodes
    (recovered from element end forces) and at element mid-points (from the
    element curvature, the cheaper and less accurate way).
    """
    n_nodes = n_el + 1
    x = np.linspace(0, L, n_nodes)
    K = np.zeros((2 * n_nodes, 2 * n_nodes))
    F = np.zeros(2 * n_nodes)
    for e in range(n_el):
        Le = x[e + 1] - x[e]
        dofs = slice(2 * e, 2 * e + 4)
        K[dofs, dofs] += element_stiffness(EI, Le)
        F[dofs] += element_load_linear(w0 * x[e] / L, w0 * x[e + 1] / L, Le)

    fixed = [0, 2 * n_nodes - 2]                     # v = 0 at both pins
    free = np.setdiff1d(np.arange(2 * n_nodes), fixed)
    u = np.zeros(2 * n_nodes)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])

    M_nodes = np.zeros(n_nodes)
    x_mid = 0.5 * (x[:-1] + x[1:])
    M_mid = np.zeros(n_el)
    for e in range(n_el):
        Le = x[e + 1] - x[e]
        ue = u[2 * e: 2 * e + 4]
        fe = element_stiffness(EI, Le) @ ue - element_load_linear(w0 * x[e] / L, w0 * x[e + 1] / L, Le)
        M_nodes[e] = fe[1]           # sagging-positive internal moment at the left end
        M_nodes[e + 1] = -fe[3]      # ... and at the right end
        # curvature at mid-element from Hermite shape-function second derivatives
        B = np.array([0.0, -1 / Le, 0.0, 1 / Le])   # d2N/dx2 at xi = 0.5
        M_mid[e] = -EI * (B @ ue)    # v is positive along the load, so M = -EI v''
    return {"x": x, "v": u[0::2], "M_nodes": M_nodes, "x_mid": x_mid, "M_mid": M_mid}


def exact_deflection(x, L, EI, w0):
    """Closed-form deflection (sagging positive) of the same beam."""
    return w0 * x * (7 * L ** 4 - 10 * L ** 2 * x ** 2 + 3 * x ** 4) / (360 * EI * L)


def exact_moment(x, L, w0):
    return w0 * L * x / 6 - w0 * x ** 3 / (6 * L)


def exact_max_moment(L, w0):
    """Peak at x = L / sqrt(3): M = w0 L^2 / (9 sqrt 3)."""
    return w0 * L ** 2 / (9 * np.sqrt(3))
