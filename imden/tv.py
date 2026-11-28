import numpy as np


def grad(u):
    gx = np.zeros_like(u)
    gy = np.zeros_like(u)
    gx[:-1] = u[1:] - u[:-1]
    gy[:, :-1] = u[:, 1:] - u[:, :-1]
    return gx, gy


def div(px, py):
    dx = np.zeros_like(px)
    dy = np.zeros_like(py)
    dx[0] = px[0]
    dx[1:-1] = px[1:-1] - px[:-2]
    dx[-1] = -px[-2]
    dy[:, 0] = py[:, 0]
    dy[:, 1:-1] = py[:, 1:-1] - py[:, :-2]
    dy[:, -1] = -py[:, -2]
    return dx + dy


def tv_norm(u):
    gx, gy = grad(u)
    return float(np.sum(np.sqrt(gx ** 2 + gy ** 2)))


def rof_energy(u, f, lam):
    return 0.5 * float(np.sum((u - f) ** 2)) + lam * tv_norm(u)


def tv_denoise(f, lam, n_iter=300, tau=0.248, tol=1e-5):
    px = np.zeros_like(f)
    py = np.zeros_like(f)
    u = f.copy()
    for _ in range(n_iter):
        gx, gy = grad(div(px, py) - f / lam)
        norm = 1 + tau * np.sqrt(gx ** 2 + gy ** 2)
        px = (px + tau * gx) / norm
        py = (py + tau * gy) / norm
        u_new = f - lam * div(px, py)
        if np.max(np.abs(u_new - u)) < tol:
            u = u_new
            break
        u = u_new
    return u
