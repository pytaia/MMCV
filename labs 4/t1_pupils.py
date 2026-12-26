# Задание 1. Запуск: python t1_pupils.py photo.jpg
import sys

import cv2
import numpy as np

from common import load, show, wait, caption, tile

KSIZE = 31
SIGMA = 7


def draw_face():
    img = np.full((500, 400, 3), (170, 160, 150), np.uint8)
    cv2.ellipse(img, (200, 250), (150, 200), 0, 0, 360, (150, 180, 225), -1)
    for x in (135, 265):
        cv2.line(img, (x - 40, 170), (x + 40, 165), (40, 50, 70), 9)           # бровь
        cv2.ellipse(img, (x, 205), (38, 18), 0, 0, 360, (245, 245, 245), -1)   # белок
        cv2.circle(img, (x, 205), 15, (40, 90, 140), -1)                        # радужка
        cv2.circle(img, (x, 205), 7, (10, 10, 10), -1)                          # зрачок
    cv2.line(img, (200, 220), (190, 300), (110, 140, 190), 4)                   # нос
    cv2.ellipse(img, (200, 350), (55, 20), 0, 0, 180, (60, 60, 170), 6)         # рот
    noise = np.random.default_rng(0).normal(0, 6, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def find_pupils(gray):
    inv = 255 - gray
    inv = cv2.GaussianBlur(inv, (0, 0), SIGMA).astype(np.float32)
    resp = -cv2.Laplacian(inv, cv2.CV_32F, ksize=KSIZE)

    h, w = gray.shape
    # глаза - в средней полосе
    area = np.zeros_like(resp)
    area[int(h * 0.2):int(h * 0.65)] = resp[int(h * 0.2):int(h * 0.65)]

    points = []
    for i in range(2):
        y, x = np.unravel_index(np.argmax(area), area.shape)
        points.append((int(x), int(y)))
        cv2.circle(area, (int(x), int(y)), w // 8, float(area.min()), -1)
    return points, resp


if len(sys.argv) > 1:
    img = load(sys.argv[1])
else:
    img = draw_face()
img = cv2.resize(img, (400, int(img.shape[0] * 400 / img.shape[1])))

points, resp = find_pupils(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
print('зрачки:', points)

out = img.copy()
for p in points:
    cv2.circle(out, p, 12, (0, 255, 0), 2)
resp_img = cv2.normalize(np.maximum(resp, 0), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
show('t1_pupils', tile([caption(img, 'face'), caption(resp_img, 'laplace'), caption(out, 'pupils')], 3))
wait()
