import numpy as np
import cv2
from scipy import ndimage


def detect_modality(path):

    p = path.lower()
    if 'us' in p or 'ultrasound' in p or 'echografie' in p:
        return 'US'
    if 'ct' in p or 'computed' in p:
        return 'CT'
    return 'US'


def preprocess(image, modality='US'):
    img = image.copy()
    if modality == 'US':
        img8 = (img * 255).astype(np.uint8)
        img8 = cv2.medianBlur(img8, 5)
        img = img8.astype(np.float64) / 255.0
        img = ndimage.gaussian_filter(img, sigma=2.0)
    else:
        # CT: CLAHE pentru contrast local mai bun pe tumori izodense,
        # urmat de gaussian usor pentru zgomot de cuantizare.
        img8 = (img * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img8 = clahe.apply(img8)
        img = img8.astype(np.float64) / 255.0
        img = ndimage.gaussian_filter(img, sigma=1.5)
    return img


def edge_map(image, modality='CT', smooth_sigma=None):
    # CT: sigma mic (2.0) - nu stergem gradientii slabi ai tumorii izodense.
    # US: sigma mare (5.0) - reducem zgomotul speckle.
    if smooth_sigma is None:
        smooth_sigma = 2.0 if modality == 'CT' else 5.0
    gx = ndimage.sobel(image, axis=1, mode='reflect')
    gy = ndimage.sobel(image, axis=0, mode='reflect')
    grad = np.sqrt(gx ** 2 + gy ** 2)
    if grad.max() > 0:
        grad = grad / grad.max()
    grad_smooth = ndimage.gaussian_filter(grad, sigma=smooth_sigma)
    if grad_smooth.max() > 0:
        grad_smooth = grad_smooth / grad_smooth.max()
    return grad_smooth