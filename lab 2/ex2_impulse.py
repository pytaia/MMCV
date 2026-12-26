# Упражнение 2
import cv2
import numpy as np

from common import show, wait, caption, tile


def enlarge(img, text):
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    img = cv2.resize(img, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    return caption(img, text)


img = np.zeros((100, 100), np.uint8)
img[50, 50] = 255

g5 = cv2.GaussianBlur(img, (5, 5), 0)     # а
g9 = cv2.GaussianBlur(img, (9, 9), 0)     # б
g5x2 = cv2.GaussianBlur(g5, (5, 5), 0)    # в

show('ex2', tile([enlarge(img, 'source'), enlarge(g5, '5x5'),
                  enlarge(g9, '9x9'), enlarge(g5x2, '5x5 twice')], 2))

np.set_printoptions(linewidth=200)
print('а) 5x5:')
print(g5[47:54, 47:54])
print('сумма =', g5.sum(dtype=int))
print('б) 9x9:')
print(g9[45:56, 45:56])
print('в) два раза 5x5:')
print(g5x2[45:56, 45:56])
print('макс. разница с 9x9 =', cv2.absdiff(g5x2, g9).max())
print('ненулевых пикселей:', cv2.countNonZero(g5x2), 'и', cv2.countNonZero(g9))
wait()
