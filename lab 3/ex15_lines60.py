# Упражнение 15
import os

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, tile, shrink


def line_kernel(angle, size=15):
    # отрезок под углом, среднее вычитаем
    k = np.zeros((size, size), np.float32)
    c = size // 2
    dx = size * np.cos(np.radians(angle))
    dy = -size * np.sin(np.radians(angle))  # y вниз
    cv2.line(k, (int(c - dx), int(c - dy)), (int(c + dx), int(c + dy)), 1, 1)
    k -= k.mean()
    return k / np.abs(k).sum()


def find_lines(gray, kernel):
    r = cv2.filter2D(gray.astype(np.float32), -1, kernel)
    return np.uint8(r > 0.6 * r.max()) * 255


kernel = line_kernel(60)

test = np.zeros((400, 400), np.uint8)
for i, a in enumerate([0, 30, 60, 90, 120, 150]):
    x = 70 + (i % 3) * 130
    y = 100 + (i // 3) * 200
    dx = 55 * np.cos(np.radians(a))
    dy = -55 * np.sin(np.radians(a))
    cv2.line(test, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), 255, 2)
    cv2.putText(test, str(a), (x - 12, y + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 128, 1)

k_img = cv2.normalize(kernel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
k_img = cv2.resize(k_img, (400, 400), interpolation=cv2.INTER_NEAREST)
show('ex15_test', tile([caption(k_img, 'kernel 60'), caption(test, 'lines'),
                        caption(find_lines(test, kernel), '60 only')], 3))

scene = cv2.cvtColor(shrink(load(os.path.join(DATA, 'rocket.jpg')), 400), cv2.COLOR_BGR2GRAY)
show('ex15_real', tile([caption(scene, 'scene'), caption(find_lines(scene, kernel), '60 deg')], 2))
wait()
