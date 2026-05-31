import numpy as np
from scipy import ndimage


def compute_gvf(edge_image, mu=0.2, iterations=80):
    
    f = edge_image.astype(np.float64)

    # Gradientul hartii de muchii
    fx = ndimage.sobel(f, axis=1, mode='reflect')
    fy = ndimage.sobel(f, axis=0, mode='reflect')

    # Initializam u, v cu gradientul imaginii
    u = fx.copy()
    v = fy.copy()

    f2 = f * f
    # Iteratii de difuzie GVF (schema Gauss-Seidel explicita)
    for _ in range(iterations):
        lap_u = ndimage.laplace(u, mode='reflect')
        lap_v = ndimage.laplace(v, mode='reflect')
        u = u + mu * lap_u - f2 * (u - fx)
        v = v + mu * lap_v - f2 * (v - fy)

    # Normalizam magnitudinea
    mag = np.sqrt(u ** 2 + v ** 2) + 1e-9
    mag_max = mag.max()
    if mag_max > 0:
        u = u / mag_max
        v = v / mag_max

    return u, v