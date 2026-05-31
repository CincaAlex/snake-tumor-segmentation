import numpy as np
import cv2
from scipy import ndimage


def detect_roi_center(image, modality='US'):
    h, w = image.shape
    img8 = (image * 255).astype(np.uint8)

    if modality == 'CT':
        _, binary = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        # Fix: THRESH_BINARY_INV detecta fundalul inchis (fals pozitiv mare).
        # Folosim THRESH_BINARY pentru a detecta leziunile hiperecogene (bright).
        # Daca tumora e hipoecogena (inchisa), imaginea ar trebui invertita
        # inainte de apel, sau se poate adauga logica adaptiva.
        blurred = cv2.GaussianBlur(img8, (9, 9), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    margin_y, margin_x = int(0.15 * h), int(0.15 * w)
    mask_center = np.zeros_like(binary)
    mask_center[margin_y:h - margin_y, margin_x:w - margin_x] = 255
    binary = cv2.bitwise_and(binary, mask_center)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return (w // 2, h // 2), min(w, h) // 6

    cy_img, cx_img = h / 2, w / 2
    best_idx = -1
    best_score = -1
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 50:
            continue
        cx, cy = centroids[i]
        dist = np.sqrt((cx - cx_img) ** 2 + (cy - cy_img) ** 2)
        score = area / (1.0 + dist)
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx < 0:
        return (w // 2, h // 2), min(w, h) // 6

    cx, cy = centroids[best_idx]
    area = stats[best_idx, cv2.CC_STAT_AREA]
    radius = int(np.sqrt(area / np.pi) * 1.9)
    radius = max(radius, min(w, h) // 8)
    radius = min(radius, int(min(cx, w - cx, cy, h - cy) - 5))
    return (int(cx), int(cy)), int(radius)


def initial_circle(center, radius, num_points=200):
    cx, cy = center
    s = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    x = cx + radius * np.cos(s)
    y = cy + radius * np.sin(s)
    return np.array([x, y]).T


def auto_init(image, modality='US', num_points=200):
    center, radius = detect_roi_center(image, modality)
    return initial_circle(center, radius, num_points), center, radius


def manual_init(image, num_points=200):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(image, cmap='gray')
    ax.set_title('Click 1: centrul tumorii.   Click 2: marginea (raza).')
    fig.canvas.manager.set_window_title('Initializare semi-automata')
    plt.tight_layout()

    pts = plt.ginput(2, timeout=0)
    plt.close(fig)

    if len(pts) < 2:
        return None

    cx, cy = pts[0]
    rx, ry = pts[1]
    radius = int(np.sqrt((rx - cx) ** 2 + (ry - cy) ** 2))
    if radius < 5:
        return None
    return initial_circle((cx, cy), radius, num_points), (int(cx), int(cy)), radius