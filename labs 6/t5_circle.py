# Задание 5. Растровая окружность и аппроксимация Дугласа — Пекера.
import os
from math import pi

import cv2
import numpy as np

from common import OUT, load, outer_contour, show, wait, caption, tile


def draw_graph(measurements, theoretical, contour_length):
    graph = np.full((440, 780, 3), 255, np.uint8)
    left, top, width, height = 75, 43, 635, 300

    def point(ratio, length):
        return left + round(ratio * width), top + height - round(length * height / 150)

    def label(text, xy, color=(35, 40, 45)):
        cv2.putText(graph, text, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.53, color, 1, cv2.LINE_AA)

    for value in range(0, 151, 25):
        x, y = point(0, value)
        cv2.line(graph, (x, y), (x + width, y), (225, 228, 230), 1)
        label(str(value), (x - 37, y + 6))
    cv2.line(graph, point(0, 0), point(1, 0), (80, 85, 90), 1)
    cv2.line(graph, point(0, 0), point(0, 150), (80, 85, 90), 1)
    points = [(0, contour_length)] + [(ratio, length) for ratio, _, length in measurements]
    cv2.polylines(graph, [np.array([point(ratio, length) for ratio, length in points])],
                  False, (198, 104, 0), 2, cv2.LINE_AA)
    cv2.line(graph, point(0, theoretical), point(1, theoretical),
             (80, 135, 80), 1, cv2.LINE_AA)
    label('Perimeter, px', (27, 24))
    label('Ideal circle: 125.7 px', (506, 80), (54, 120, 54))
    for ratio, length in points:
        x, y = point(ratio, length)
        cv2.circle(graph, (x, y), 5, (198, 104, 0), -1, cv2.LINE_AA)
        label(f'{ratio:.0%}', (x - 12, 373))
        label(f'{length:.1f}', (x + 8, y - 10))
    label('Epsilon (% of 125.7 px)', (285, 418))
    return graph


def main():
    radius = 20
    y, x = np.indices((96, 96))
    mask = np.where((x - 48)**2 + (y - 48)**2 <= radius**2, 255, 0).astype(np.uint8)
    show('lab6_t5_circle', cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    image = load(os.path.join(OUT, 'lab6_t5_circle.png'))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contour = outer_contour(binary)
    theoretical = 2 * pi * radius
    length = cv2.arcLength(contour, True)
    steps = np.diff(np.vstack((contour.reshape(-1, 2), contour[0])), axis=0)
    diagonals = np.count_nonzero(np.count_nonzero(steps, axis=1) == 2)
    axial = len(steps) - diagonals
    assert np.isclose(length, axial + diagonals * np.sqrt(2))
    print(f'circle={theoretical:.6f}, contour={length:.6f}, axial={axial}, diagonal={diagonals}')

    measurements = []
    panels = []
    for ratio in (0.10, 0.33, 0.66, 0.90):
        epsilon = 125.7 * ratio
        polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 1, 2)
        perimeter = cv2.arcLength(polygon, True)
        measurements.append((ratio, len(polygon), perimeter))
        print(f'{ratio:.0%}: epsilon={epsilon:.3f}, vertices={len(polygon)}, length={perimeter:.6f}')
        overlay = cv2.resize(image, (250, 250), interpolation=cv2.INTER_NEAREST)
        points = np.rint((polygon + 0.5) * 250 / 96 - 0.5).astype(np.int32)
        cv2.polylines(overlay, [points], True, (0, 190, 255), 2, cv2.LINE_AA)
        for point in points.reshape(-1, 2):
            cv2.circle(overlay, tuple(point), 4, (60, 110, 255), -1, cv2.LINE_AA)
        panels.append(caption(overlay, f'{ratio:.0%} | vertices: {len(polygon)}'))
    show('lab6_t5_approximations', tile(panels, 2))
    show('lab6_t5_perimeter_graph', draw_graph(measurements, theoretical, length))
    wait()


if __name__ == '__main__':
    main()
