# Упражнение 16
import os
import time

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, tile

img = load(os.path.join(DATA, 'rocket.jpg'))

kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16
row = np.array([[1, 2, 1]], np.float32) / 4
col = row.T

a = cv2.filter2D(img, -1, kernel)                     # а
b = cv2.filter2D(cv2.filter2D(img, -1, row), -1, col)  # б
show('ex16', tile([caption(img, 'source'), caption(a, '3x3'), caption(b, 'row, then col')], 3))
print('макс. разница между а и б:', cv2.absdiff(a, b).max())

# в)
for k in (3, 15, 31):
    g = cv2.getGaussianKernel(k, 0)
    t = time.perf_counter()
    for _ in range(5):
        cv2.filter2D(img, -1, g @ g.T)
    t_full = time.perf_counter() - t

    t = time.perf_counter()
    for _ in range(5):
        cv2.sepFilter2D(img, -1, g, g)
    t_sep = time.perf_counter() - t
    print(f'{k}x{k}: {k * k} против {2 * k} умножений, время {t_full:.3f} c против {t_sep:.3f} c')
wait()
