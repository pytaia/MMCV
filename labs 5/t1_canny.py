# Задание 1. Пороговый гистерезис Canny.
import os

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, tile, shrink


def main():
    source = load(os.path.join(DATA, 'bicycle.jpg'), cv2.IMREAD_GRAYSCALE)
    gray = shrink(source, 360)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.1)
    show('lab5_t1_source', gray)

    for high in (35, 75, 125, 175, 225):
        panels = []
        print(f'high={high}', end='')
        for ratio in (1.5, 2.75, 4):
            low = high / ratio
            edges = cv2.Canny(gray, low, high, L2gradient=True)
            count = np.count_nonzero(edges)
            print(f' | {ratio:g}:1 low={low:.1f}, {count} ({100 * count / edges.size:.2f}%)', end='')
            panels.append(caption(edges, f'{ratio:g}:1 | low={low:.1f}, high={high}'))
        print()
        show(f'lab5_t1_high_{high}', tile(panels, 3))
    wait()


if __name__ == '__main__':
    main()
