"""Multi-view geometry helpers (extracted from the research tree)."""
import numpy as np

def as_w2c(R, t, invert):
    """Return world->cam (R,t). If stored is cam->world, set invert=True."""
    if invert:
        return R.T, -R.T @ t
    return R, t


def fundamental(Ki, Ri, ti, Kj, Rj, tj):
    """F mapping a point in cam i to its epipolar line in cam j (x_j^T F x_i = 0).
    Ri,ti / Rj,tj are world->cam."""
    Rij = Rj @ Ri.T
    tij = tj - Rij @ ti
    tx = np.array([[0, -tij[2], tij[1]], [tij[2], 0, -tij[0]], [-tij[1], tij[0], 0]])
    E = tx @ Rij
    return np.linalg.inv(Kj).T @ E @ np.linalg.inv(Ki)


def line_pt_dist(line, pt):
    a, b, c = line
    return abs(a * pt[0] + b * pt[1] + c) / (np.hypot(a, b) + 1e-9)

def auto_center(cams):
    """Least-squares closest point to all optical axes (rays C + s*d).
    cams: dict/iterable of (K, R, t) with R,t world->cam."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    vals = cams.values() if hasattr(cams, 'values') else cams
    for K, R, t in vals:
        C = -R.T @ t
        d = R.T @ np.array([0., 0., 1.])
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ C
    return np.linalg.solve(A, b)
