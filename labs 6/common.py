import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(ROOT, 'output')

# NOSHOW=1 - без окон, только сохранение
SHOW = os.environ.get('NOSHOW') != '1'


def load(path, flags=cv2.IMREAD_COLOR):
    img = cv2.imread(path, flags)
    if img is None:
        raise FileNotFoundError('не получилось открыть ' + path)
    return img


def show(name, img):
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(os.path.join(OUT, name + '.png'), img)
    if SHOW:
        cv2.imshow(name, img)


def wait():
    if SHOW:
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def caption(img, text):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img = img.copy()
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    return img


def tile(images, cols):
    images = [cv2.cvtColor(i, cv2.COLOR_GRAY2BGR) if i.ndim == 2 else i for i in images]
    while len(images) % cols:
        images.append(np.zeros_like(images[0]))
    rows = [np.hstack(images[i:i + cols]) for i in range(0, len(images), cols)]
    return np.vstack(rows)


def shrink(img, max_side=600):
    k = max_side / max(img.shape[:2])
    if k >= 1:
        return img
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def outer_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea, default=None)
    if contour is None or cv2.contourArea(contour) == 0:
        raise ValueError('Не найден внешний контур ненулевой площади.')
    return contour


def transform_mask(mask, angle, scale):
    height, width = mask.shape
    center = ((width - 1) / 2, (height - 1) / 2)
    transform = cv2.getRotationMatrix2D(center, angle, scale)
    return cv2.warpAffine(mask, transform, (width, height), flags=cv2.INTER_NEAREST)
