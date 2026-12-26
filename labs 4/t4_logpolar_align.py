# Задание 4
import cv2
import numpy as np

from common import show, wait, caption, tile

N = 400
M = N / np.log(N)


def square(side, angle, center):
    img = np.zeros((N, N), np.uint8)
    pts = cv2.boxPoints((center, (side, side), angle)).astype(np.int32)
    cv2.polylines(img, [pts], True, 255, 3)
    return img


def center_of_mass(img):
    m = cv2.moments(img, True)
    return m['m10'] / m['m00'], m['m01'] / m['m00']


def logpolar(img):
    flags = cv2.WARP_POLAR_LOG | cv2.WARP_FILL_OUTLIERS | cv2.INTER_LINEAR
    return cv2.warpPolar(img, (N, N), center_of_mass(img), N, flags)


def contour_line(lp):
    return np.argmax(lp > 127, axis=1).astype(np.float32)


def align(ref, lp):
    a = contour_line(ref)
    b = contour_line(lp)
    dx = b.mean() - a.mean()
    a -= a.mean()
    b -= b.mean()
    errors = [np.sum((np.roll(b, -s) - a) ** 2) for s in range(N)]
    dy = int(np.argmin(errors))

    out = np.roll(lp, -dy, axis=0)
    out = cv2.warpAffine(out, np.float32([[1, 0, -dx], [0, 1, 0]]), (N, N))
    return out, np.exp(dx / M), dy * 360 / N


shapes = {'big': square(200, 0, (200, 200)),
          'small': square(90, 0, (150, 230)),
          'big rot': square(200, 30, (210, 190)),
          'small rot': square(90, 30, (250, 160))}
lps = {name: logpolar(img) for name, img in shapes.items()}

aligned = {}
for name in shapes:
    aligned[name], scale, angle = align(lps['big'], lps[name])
    diff = cv2.absdiff(lps['big'], aligned[name]).mean()
    print(f'{name}: масштаб {scale:.2f}, поворот {angle:.1f}, разница с big после сдвига {diff:.2f}')

show('t4_squares', tile([caption(img, name) for name, img in shapes.items()], 4))
show('t4_logpolar', tile([caption(img, name) for name, img in lps.items()], 4))
show('t4_aligned', tile([caption(img, name) for name, img in aligned.items()], 4))
wait()
