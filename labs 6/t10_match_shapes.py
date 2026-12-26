# Задание 10. Измерение сходства фигуры и её преобразований.
import csv
import os

import cv2
import numpy as np

from common import OUT, outer_contour, transform_mask, show, wait, caption, tile


def main():
    figure = np.zeros((320, 320), np.uint8)
    points = np.array([(85, 121), (167, 121), (167, 85), (236, 148), (184, 224),
                       (183, 190), (126, 190), (126, 217), (85, 217)], np.int32)
    cv2.fillPoly(figure, [points], 255)
    control = np.zeros_like(figure)
    cv2.ellipse(control, (160, 160), (75, 45), 0, 0, 360, 255, -1)

    images = [('original', figure), ('scale_0.65', transform_mask(figure, 0, 0.65)),
              ('rotate_37', transform_mask(figure, 37, 1)),
              ('rotate_-29_scale_1.25', transform_mask(figure, -29, 1.25)),
              ('control_ellipse', control)]
    methods = (cv2.CONTOURS_MATCH_I1, cv2.CONTOURS_MATCH_I2, cv2.CONTOURS_MATCH_I3)
    reference = outer_contour(figure)
    rows = []
    panels = []
    for label, mask in images:
        assert not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        show(f'lab6_t10_{label}', mask)
        contour = outer_contour(mask)
        distances = [cv2.matchShapes(reference, contour, method, 0) for method in methods]
        print(label, ' '.join(f'{value:.8f}' for value in distances))
        rows.append([label, *distances])
        panels.append(caption(mask, f'{label.replace("_", " ")}  |  I1={distances[0]:.4f}'))
    assert all(value == 0 for value in rows[0][1:])
    for variant in rows[1:-1]:
        assert variant[1] < rows[-1][1] and variant[3] < rows[-1][3]
    with open(os.path.join(OUT, 'lab6_t10_distances.csv'), 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['variant', 'I1', 'I2', 'I3'])
        writer.writerows(rows)
    show('lab6_t10_comparison', tile(panels, 3))
    wait()


if __name__ == '__main__':
    main()
