import os
import cv2
import numpy as np

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')


def is_image_file(name):
    return name.lower().endswith(IMG_EXT) and 'thumbs' not in name.lower()


def is_marked_path(path):
    p = path.lower().replace(' ', '')
    return 'marcat' in p and 'nemarcat' not in p


def list_unmarked_images(base_dir):
    results = []
    for root, _, files in os.walk(base_dir):
        for f in files:
            if not is_image_file(f):
                continue
            full = os.path.join(root, f)
            name_lower = f.lower()
            if 'nemarcat' in name_lower:
                results.append(full)
            elif not is_marked_path(root) and 'marcat' not in name_lower:
                results.append(full)
    results.sort()
    return results


def find_marked_pair(image_path):
    name = os.path.basename(image_path)
    parent = os.path.dirname(image_path)
    name_lower = name.lower()

    if 'nemarcat' in name_lower:
        target = name_lower.replace('nemarcat', 'marcat')
        for f in os.listdir(parent):
            if f.lower() == target:
                return os.path.join(parent, f)
        return None

    grandparent = os.path.dirname(parent)
    folder = os.path.basename(parent).lower().replace(' ', '')
    for d in os.listdir(grandparent):
        d_norm = d.lower().replace(' ', '')
        if 'marcat' in d_norm and folder in d_norm.replace('_marcat', '').replace('marcat', ''):
            candidate = os.path.join(grandparent, d, name)
            if os.path.exists(candidate):
                return candidate
    return None


def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Nu pot incarca: {path}')
    return img.astype(np.float64) / 255.0


def load_color(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'Nu pot incarca: {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
