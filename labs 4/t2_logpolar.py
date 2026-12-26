# Задание 2
import cv2
import numpy as np

from common import show, wait, caption, tile

N = 400


def logpolar(img, center):
    # без WARP_FILL_OUTLIERS за краем остаётся мусор
    flags = cv2.WARP_POLAR_LOG | cv2.WARP_FILL_OUTLIERS | cv2.INTER_LINEAR
    return cv2.warpPolar(img, (N, N), center, N, flags)


def mark(img, center, text):
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.circle(img, center, 5, (0, 0, 255), -1)
    return caption(img, text)


square = np.zeros((N, N), np.uint8)
cv2.rectangle(square, (120, 120), (280, 280), 255, 3)
circle = np.zeros((N, N), np.uint8)
cv2.circle(circle, (200, 200), 100, 255, 3)

cases = [(square, (200, 200), 'square, center'),
         (square, (120, 120), 'a: vertex'),
         (circle, (200, 285), 'b: inside, near edge'),
         (circle, (200, 315), 'c: outside, near edge')]
res = []
for img, center, text in cases:
    res.append(mark(img, center, text))
    res.append(caption(logpolar(img, center), 'log-polar'))
show('t2_logpolar', tile(res, 4))
wait()
