# Упражнение 18
import cv2
import numpy as np

from common import show, wait, caption, tile


def to_img(x):
    return cv2.normalize(np.abs(x), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


# а)
img = np.full((400, 400), 255, np.uint8)
for r in range(30, 200, 30):
    cv2.circle(img, (200, 200), r, 0, 2, cv2.LINE_AA)
for angle in range(0, 180, 30):
    dx = int(200 * np.cos(np.radians(angle)))
    dy = int(200 * np.sin(np.radians(angle)))
    cv2.line(img, (200 - dx, 200 - dy), (200 + dx, 200 + dy), 0, 2, cv2.LINE_AA)
show('ex18_target', img)

# б)
f = img.astype(np.float32)
res = [caption(img, 'target')]
for k in (3, 5, 9, 13):
    dx = cv2.Sobel(f, -1, 1, 0, ksize=k)
    dy = cv2.Sobel(f, -1, 0, 1, ksize=k)
    lap = cv2.Laplacian(f, -1, ksize=k)
    res.append(caption(to_img(cv2.magnitude(dx, dy)), f'1st k={k}'))
    res.append(caption(to_img(lap), f'2nd k={k}'))
show('ex18_derivatives', tile(res, 3))
wait()
