# Упражнение 13
import os

import cv2

from common import DATA, load, show, wait, caption, tile, shrink

img = shrink(load(os.path.join(DATA, 'rocket.jpg')), 400)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

types = [('BINARY', cv2.THRESH_BINARY), ('BINARY_INV', cv2.THRESH_BINARY_INV),
         ('TRUNC', cv2.THRESH_TRUNC), ('TOZERO', cv2.THRESH_TOZERO),
         ('TOZERO_INV', cv2.THRESH_TOZERO_INV)]

res = [caption(gray, 'gray')]
for name, t in types:
    _, th = cv2.threshold(gray, 128, 255, t)
    res.append(caption(th, name))
show('ex13_threshold', tile(res, 3))

# а) C = 5, б) C = 0 и -5
methods = [('MEAN', cv2.ADAPTIVE_THRESH_MEAN_C), ('GAUSS', cv2.ADAPTIVE_THRESH_GAUSSIAN_C)]
for C in (5, 0, -5):
    res = []
    for mname, m in methods:
        for tname, t in types[:2]:
            th = cv2.adaptiveThreshold(gray, 255, m, t, 11, C)
            res.append(caption(th, f'{mname} {tname} C={C}'))
    show(f'ex13_adaptive_C{C}', tile(res, 2))
wait()
