# Задания 6 и 7. Моменты площади и пикселей обводки.
import cv2
import numpy as np

from common import outer_contour, transform_mask, show, wait, caption, tile


def main():
    bottle = np.zeros((320, 320), np.uint8)
    vertices = np.array([(149, 77), (171, 77), (171, 114), (188, 128),
                         (197, 149), (194, 235), (188, 245), (131, 245),
                         (125, 235), (125, 151), (133, 129), (149, 113)], np.int32)
    cv2.fillPoly(bottle, [vertices], 255)
    panels = []
    for label, angle, scale in [('Original', 0, 1), ('Half size', 0, 0.5),
                                ('Larger / rotated', 36, 1.35)]:
        contour = outer_contour(transform_mask(bottle, angle, scale))
        filled, outline = np.zeros_like(bottle), np.zeros_like(bottle)
        cv2.drawContours(filled, [contour], 0, 255, cv2.FILLED)
        cv2.drawContours(outline, [contour], 0, 255, 1)
        area_moments = cv2.moments(filled, binaryImage=True)
        border_moments = cv2.moments(outline, binaryImage=True)
        intensity_moments = cv2.moments(filled, binaryImage=False)
        polygon_moments = cv2.moments(contour)
        assert area_moments['m00'] == np.count_nonzero(filled)
        assert intensity_moments['m00'] == 255 * area_moments['m00']
        assert cv2.moments(contour, binaryImage=True) == polygon_moments
        area_hu = cv2.HuMoments(area_moments)[0, 0]
        border_hu = cv2.HuMoments(border_moments)[0, 0]
        print(f'{label}: m00={area_moments["m00"]:.0f}/{intensity_moments["m00"]:.0f}'
              f'/{polygon_moments["m00"]:.1f}, phi1 area={area_hu:.6f}, outline={border_hu:.6f}')
        panels.extend([caption(filled, label + ' | filled'), caption(outline, '1 px outline')])
    show('lab6_t6_t7_bottle', tile(panels, 2))
    wait()


if __name__ == '__main__':
    main()
