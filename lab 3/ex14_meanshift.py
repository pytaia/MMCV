# Упражнение 14
import os

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, tile, shrink

img = shrink(load(os.path.join(DATA, 'rocket.jpg')), 600)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(cv2.GaussianBlur(gray, (7, 7), 0), 60, 140)

seg = cv2.pyrMeanShiftFiltering(img, sp=15, sr=40)

inside = cv2.GaussianBlur(seg, (9, 9), 0)
border = cv2.GaussianBlur(img, (3, 3), 0)

alpha = cv2.dilate(edges, None)
alpha = cv2.GaussianBlur(alpha, (5, 5), 0).astype(np.float32) / 255
alpha = alpha[:, :, None]
result = (alpha * border + (1 - alpha) * inside).astype(np.uint8)

bilateral = cv2.bilateralFilter(img, 9, 75, 75)

show('ex14_all', tile([caption(img, 'source'), caption(edges, 'edges'), caption(seg, 'meanshift'),
                       caption(result, 'result'), caption(bilateral, 'bilateral')], 3))
wait()
