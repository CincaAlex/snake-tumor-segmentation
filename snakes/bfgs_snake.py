import numpy as np
from functools import partial
from scipy import optimize, ndimage
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def snake_energy(flat_pts, gvf_u, gvf_v, edge_dist, alpha, beta, gamma_area,
                 init_cx, init_cy, init_r):
    pts = flat_pts.reshape(-1, 2)
    h, w = edge_dist.shape

    r0 = np.clip(pts[:, 0], 0, h - 1)
    c0 = np.clip(pts[:, 1], 0, w - 1)

    # Energia externa: minimizam zona cu gradient mare (GVF)
    # GVF e deja un camp atractiv spre muchii, deci minimizam -|GVF|
    gu = ndimage.map_coordinates(gvf_u, [r0, c0], order=1)
    gv = ndimage.map_coordinates(gvf_v, [r0, c0], order=1)
    gvf_mag = np.sqrt(gu**2 + gv**2)
    external = -np.sum(gvf_mag)

    # Energia interna: uniformitate distante intre puncte
    prev_pts = np.roll(pts, 1, axis=0)
    next_pts = np.roll(pts, -1, axis=0)
    disp = pts - prev_pts
    point_dist = np.sqrt(disp[:, 0]**2 + disp[:, 1]**2)
    mean_d = np.mean(point_dist)
    spacing = np.sum((point_dist - mean_d)**2)

    # Energia de curbura
    curv = prev_pts - 2 * pts + next_pts
    curvature = np.sum(curv[:, 0]**2 + curv[:, 1]**2)

    # Penalizare daca conturul se contracta prea mult fata de init
    cx = np.mean(pts[:, 1])
    cy = np.mean(pts[:, 0])
    radii = np.sqrt((pts[:, 1] - cx)**2 + (pts[:, 0] - cy)**2)
    mean_r = np.mean(radii)
    # Daca raza medie scade sub 40% din raza initiala, penalizam puternic
    min_r = 0.4 * init_r
    area_penalty = max(0.0, min_r - mean_r)**2 * 10.0

    return external + alpha * spacing + beta * curvature + gamma_area * area_penalty


def run(image, init_contour, edge_image=None, alpha=0.15, beta=0.08,
        gamma_area=2.0, max_iter=300, n_points=60):
    
    if edge_image is None:
        edge_image = np.zeros_like(image)

    # Calculeaza GVF
    from gvf import compute_gvf
    gvf_u, gvf_v = compute_gvf(edge_image, mu=0.2, iterations=80)

    # Resampleaza conturul initial la n_points
    total = len(init_contour)
    idx = np.round(np.linspace(0, total - 1, n_points)).astype(int)
    init_small = init_contour[idx]

    # Calculeaza centrul si raza initiala
    init_cx = np.mean(init_small[:, 0])
    init_cy = np.mean(init_small[:, 1])
    init_r = np.mean(np.sqrt((init_small[:, 0] - init_cx)**2 +
                              (init_small[:, 1] - init_cy)**2))

    # Conversie la (row, col) pentru optimizare
    pts = np.zeros_like(init_small)
    pts[:, 0] = init_small[:, 1]  # row = y
    pts[:, 1] = init_small[:, 0]  # col = x

    cost = partial(snake_energy,
                   gvf_u=gvf_u, gvf_v=gvf_v, edge_dist=edge_image,
                   alpha=alpha, beta=beta, gamma_area=gamma_area,
                   init_cx=init_cx, init_cy=init_cy, init_r=init_r)

    res = optimize.minimize(cost, pts.ravel(), method='BFGS',
                            options={'maxiter': max_iter, 'disp': False})
    optimal = res.x.reshape(-1, 2)

    # Conversie inapoi la (x, y)
    final = np.zeros_like(optimal)
    final[:, 0] = optimal[:, 1]
    final[:, 1] = optimal[:, 0]
    return final, [init_small.copy(), final.copy()]