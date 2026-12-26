# Упражнение 8
import cv2
import numpy as np

from common import show, wait, caption, tile
from ex5_cup_contour import cup_mask


def fill(img, x, y, value):
    return cv2.floodFill(img, None, (x, y), value, flags=8)[0]


def largest_only(mask):
    img = mask.copy()
    best = None
    best_area = 0
    areas = []
    while True:
        ys, xs = np.nonzero(img == 255)
        if len(xs) == 0:
            break
        x, y = int(xs[0]), int(ys[0])
        area = fill(img, x, y, 100)
        areas.append(area)
        if area > best_area:
            if best is not None:
                fill(img, best[0], best[1], 0)
            best = (x, y)
            best_area = area
        else:
            fill(img, x, y, 0)
    if best is not None:
        fill(img, best[0], best[1], 255)
    return img, areas


if __name__ == '__main__':
    opened = cup_mask()[2]
    result, areas = largest_only(opened)
    show('ex8_largest', result)
    show('ex8_before_after', tile([caption(opened, 'mask from ex5'), caption(result, 'largest')], 2))
    print('нашлось областей:', len(areas))
    print('площади:', sorted(areas, reverse=True))
    print('осталась область площадью', cv2.countNonZero(result))
    wait()
