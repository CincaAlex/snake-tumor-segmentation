import numpy as np
import scipy.linalg
from scipy.interpolate import RectBivariateSpline
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from .kass_classic import build_matrix_A, cap_step, normals


def run(image, init_contour, edge_image=None, alpha=0.005, beta=0.05,
        gamma=0.01, w_edge=1.0, force_scale=150.0, k_balloon=1.2,
        damping_factor=10.0, max_iter=1200, max_step=1.5, convergence=0.05,
        use_gvf=True):

    if edge_image is None:
        edge_image = np.zeros_like(image)

    h, w = edge_image.shape

    if use_gvf:
        from gvf import compute_gvf
        gvf_u, gvf_v = compute_gvf(edge_image, mu=0.2, iterations=80)
        rows, cols = np.arange(h), np.arange(w)
        interp_u = RectBivariateSpline(rows, cols, gvf_u, kx=2, ky=2, s=0)
        interp_v = RectBivariateSpline(rows, cols, gvf_v, kx=2, ky=2, s=0)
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
            fx = force_scale * interp_u(y, x, grid=False)
            fy = force_scale * interp_v(y, x, grid=False)
        else:
            fx = force_scale * interp_e(y, x, dx=0, dy=1, grid=False)
            fy = force_scale * interp_e(y, x, dx=1, dy=0, grid=False)

        nx, ny = normals(x, y)
        edge_strength = interp_e(y, x, grid=False)
        damping = 1.0 - np.tanh(damping_factor * edge_strength)
        bx = k_balloon * nx * damping
        by = k_balloon * ny * damping

        x_new = A_inv @ (gamma * x + fx + bx)
        y_new = A_inv @ (gamma * y + fy + by)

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