# Задание 2. Отрезки и окружности по Хафу.
import os

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, tile, shrink


def main():
    cv2.setRNGSeed(0)
    image = shrink(load(os.path.join(DATA, 'bicycle.jpg')), 600)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv2.Canny(gray, 35, 85)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 22,
                           minLineLength=35, maxLineGap=7)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=140,
                              param1=85, param2=55, minRadius=62, maxRadius=108)

    line_view = image.copy()
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(line_view, (x1, y1), (x2, y2), (25, 115, 15), 2, cv2.LINE_AA)
    circle_view = image.copy()
    if circles is not None:
        for x, y, radius in np.rint(circles.reshape(-1, 3)).astype(int):
            cv2.circle(circle_view, (x, y), radius, (35, 25, 105), 2, cv2.LINE_AA)
            cv2.circle(circle_view, (x, y), 3, (35, 25, 105), -1)
            print(f'circle: center=({x}, {y}), r={radius}')
    line_count = 0 if lines is None else len(lines)
    circle_count = 0 if circles is None else circles.size // 3
    print(f'lines={line_count}, circles={circle_count}')

    panels = [caption(image, 'Input'), caption(edges, 'Canny'),
              caption(line_view, f'HoughLinesP: {line_count}'),
              caption(circle_view, f'HoughCircles: {circle_count}')]
    show('lab5_t2_hough', tile([shrink(panel, 440) for panel in panels], 2))
    wait()


if __name__ == '__main__':
    main()
