# Задание 5. Поиск тёмных горизонтальных и вертикальных линий.
import os

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, tile


def window_sums(integral, width, height):
    return (integral[height:, width:] - integral[:-height, width:]
            - integral[height:, :-width] + integral[:-height, :-width])


def horizontal_response(integral, shape, length=41, band=3):
    # Три одинаковые полосы. Отклик положителен, если центр темнее соседей.
    bands = window_sums(integral, length, band)
    response = (bands[:-2 * band] + bands[2 * band:] - 2 * bands[band:-band])
    response = response / (2 * length * band)
    y, x = 3 * band // 2, length // 2
    centered = np.zeros(shape, np.float32)
    centered[y:y + response.shape[0], x:x + response.shape[1]] = response
    return centered


def analyze(name, image, length, threshold, min_run, bright=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    integral = cv2.integral(gray, sdepth=cv2.CV_64F)
    horizontal = horizontal_response(integral, gray.shape, length=length)
    vertical = horizontal_response(cv2.integral(gray.T, sdepth=cv2.CV_64F),
                                   gray.T.shape, length=length).T
    if bright:
        horizontal *= -1
        vertical *= -1

    horizontal_mask = cv2.morphologyEx(
        (horizontal > threshold).astype(np.uint8),
        cv2.MORPH_OPEN, np.ones((1, min_run), np.uint8))
    vertical_mask = cv2.morphologyEx(
        (vertical > threshold).astype(np.uint8),
        cv2.MORPH_OPEN, np.ones((min_run, 1), np.uint8))

    overlay = image.copy()
    overlay[horizontal_mask != 0] = (15, 30, 230)
    overlay[vertical_mask != 0] = (220, 110, 0)
    overlay[(horizontal_mask & vertical_mask) != 0] = (190, 0, 170)

    print(f'{name}: horizontal pixels={horizontal_mask.sum()}, vertical pixels={vertical_mask.sum()}')
    gray_integral = cv2.normalize(integral[1:, 1:], None, 0, 255, cv2.NORM_MINMAX,
                                  dtype=cv2.CV_8U)
    panels = [caption(gray, 'Input'), caption(gray_integral, 'Integral image'),
              caption(horizontal.clip(0, 255).astype(np.uint8), 'Horizontal response'),
              caption(vertical.clip(0, 255).astype(np.uint8), 'Vertical response'),
              caption(overlay, 'Detected lines')]
    show(name, tile(panels, 3))


def main():
    analyze('lab5_t5_integral_lines', load(os.path.join(DATA, 'target.png')), 41, 105, 25)
    analyze('lab5_t5_brick', load(os.path.join(DATA, 'brick.png')), 25, 11, 13, bright=True)
    wait()


if __name__ == '__main__':
    main()
