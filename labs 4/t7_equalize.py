# Задание 7
import os

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, shrink


def equalize(img):
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def hist_image(img, w, h=300):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    cdf = hist.cumsum() / hist.sum()
    hist = hist / hist.max()

    pic = np.full((h, 256, 3), 255, np.uint8)
    for x in range(256):
        cv2.line(pic, (x, h), (x, h - int(hist[x] * (h - 10))), (120, 120, 120))
    pts = np.column_stack([np.arange(256), h - cdf * (h - 10)]).astype(np.int32)
    cv2.polylines(pic, [pts], False, (0, 0, 255), 2)
    return cv2.resize(pic, (w, h))


src = shrink(load(os.path.join(DATA, 'rocket.jpg')), 400)
size = (src.shape[1], src.shape[0])
images = [('launch pad', src),
          ('dark', cv2.convertScaleAbs(src, alpha=0.35, beta=15)),
          ('washed out', cv2.convertScaleAbs(src, alpha=0.4, beta=150)),
          ('bicycle', cv2.resize(load(os.path.join(DATA, 'bicycle.jpg')), size)),
          ('target', cv2.resize(load(os.path.join(DATA, 'target.png')), size))]

for name, img in images:
    eq = equalize(img)
    w = img.shape[1]
    top = np.hstack([caption(img, name), caption(eq, 'equalized')])
    bottom = np.hstack([hist_image(img, w), hist_image(eq, w)])
    show('t7_' + name.replace(' ', '_'), np.vstack([top, bottom]))
wait()
