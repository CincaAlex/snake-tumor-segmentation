import numpy as np
import scipy.linalg
from scipy.interpolate import RectBivariateSpline
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build_matrix_A(n, alpha, beta):
    r = 2 * alpha + 6 * beta
    q = -alpha - 4 * beta
    p = beta
    A = r * np.eye(n) \
        + q * (np.roll(np.eye(n), -1, axis=0) + np.roll(np.eye(n), -1, axis=1)) \
        + p * (np.roll(np.eye(n), -2, axis=0) + np.roll(np.eye(n), -2, axis=1))
    return A


def cap_step(dx, dy, max_step):
    mag = np.sqrt(dx ** 2 + dy ** 2)
    over = mag > max_step
    if over.any():
        scale = np.where(over, max_step / (mag + 1e-9), 1.0)
        dx = dx * scale
        dy = dy * scale
    return dx, dy


def normals(x, y):
    dx = np.roll(x, -1) - np.roll(x, 1)
    dy = np.roll(y, -1) - np.roll(y, 1)
    norm = np.sqrt(dx ** 2 + dy ** 2) + 1e-9
    nx = dy / norm
    ny = -dx / norm
    return nx, ny


def run(image, init_contour, edge_image=None, alpha=0.005, beta=0.05,
        gamma=0.01, w_edge=1.0, force_scale=150.0, k_shrink=-0.3,
        damping_factor=8.0, max_iter=1200, max_step=2.0, convergence=0.05,
        use_gvf=True):

    if edge_image is None:
        edge_image = np.zeros_like(image)

    h, w = edge_image.shape

    if use_gvf:
        from gvf import compute_gvf
        gvf_u, gvf_v = compute_gvf(edge_image, mu=0.2, iterations=80)
        # Interpolare separata pentru cele doua componente GVF
        rows = np.arange(h)
        cols = np.arange(w)
        interp_u = RectBivariateSpline(rows, cols, gvf_u, kx=2, ky=2, s=0)
        interp_v = RectBivariateSpline(rows, cols, gvf_v, kx=2, ky=2, s=0)
        # Pastram si interpolarea pe edge_image pentru damping
        external = w_edge * edge_image
        interp_e = RectBivariateSpline(rows, cols, external, kx=2, ky=2, s=0)
    else:
        external = w_edge * edge_image
        interp_e = RectBivariateSpline(np.arange(h), np.arange(w), external, kx=2, ky=2, s=0)

    x = init_contour[:, 0].astype(float)
    y = init_contour[:, 1].astype(float)
    n = len(x)

    A = build_matrix_A(n, alpha, beta)
    A_inv = scipy.linalg.inv(A + gamma * np.eye(n))

    history = [np.array([x, y]).T.copy()]
    prev_x = np.zeros((10, n))
    prev_y = np.zeros((10, n))

    for i in range(max_iter):
        if use_gvf:
            # GVF: u=componenta x (col), v=componenta y (row)
            fx = force_scale * interp_u(y, x, grid=False)
            fy = force_scale * interp_v(y, x, grid=False)
        else:
            fx = force_scale * interp_e(y, x, dx=0, dy=1, grid=False)
            fy = force_scale * interp_e(y, x, dx=1, dy=0, grid=False)

        nx, ny = normals(x, y)
        edge_strength = interp_e(y, x, grid=False)
        damping = 1.0 - np.tanh(damping_factor * edge_strength)
        sx = k_shrink * nx * damping
        sy = k_shrink * ny * damping

        x_new = A_inv @ (gamma * x + fx + sx)
        y_new = A_inv @ (gamma * y + fy + sy)

        dx_step = x_new - x
        dy_step = y_new - y
        dx_step, dy_step = cap_step(dx_step, dy_step, max_step)

        x = np.clip(x + dx_step, 0, w - 1)
        y = np.clip(y + dy_step, 0, h - 1)

        if i % 5 == 0:
            history.append(np.array([x, y]).T.copy())

        j = i % 10
        prev_x[j] = x
        prev_y[j] = y
        if i >= 10:
            dist = np.min(np.max(np.abs(prev_x - x[None, :]) + np.abs(prev_y - y[None, :]), axis=1))
            if dist < convergence:
                break

    return np.array([x, y]).T, history