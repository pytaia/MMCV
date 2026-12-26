# Задание 10. Выбор двух сегментов и размытие окружения.
import os

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, tile, shrink


def segment_mask(segmented, seed, tolerance=20):
    height, width = segmented.shape[:2]
    flood_mask = np.zeros((height + 2, width + 2), np.uint8)
    delta = (tolerance,) * 3
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    count, _, _, _ = cv2.floodFill(segmented, flood_mask, seed, (0, 0, 0),
                                  loDiff=delta, upDiff=delta, flags=flags)
    return flood_mask[1:-1, 1:-1], count


def main():
    image = shrink(load(os.path.join(DATA, 'bicycle.jpg')), 600)
    segmented = cv2.pyrMeanShiftFiltering(image, sp=16, sr=25, maxLevel=1)
    seeds = [(95, 105), (480, 388)]
    first, first_count = segment_mask(segmented, seeds[0])
    second, second_count = segment_mask(segmented, seeds[1])
    assert not np.any(first & second)
    keep = (first | second) != 0

    result = cv2.GaussianBlur(image, (0, 0), 11)
    result[keep] = image[keep]

    seed_view = segmented.copy()
    for seed in seeds:
        cv2.circle(seed_view, seed, 5, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(seed_view, seed, 3, (255, 255, 255), -1, cv2.LINE_AA)
    mask_view = np.zeros_like(image)
    mask_view[first != 0] = (10, 155, 255)
    mask_view[second != 0] = (255, 200, 30)

    changed_outside = np.count_nonzero(np.any(result[~keep] != image[~keep], axis=1))
    print(f'seed 1={seeds[0]}: {first_count}, seed 2={seeds[1]}: {second_count}')
    print(f'kept={keep.sum()}, changed outside mask={changed_outside}')
    panels = [caption(image, 'Input'), caption(seed_view, 'Mean shift and seeds'),
              caption(mask_view, 'Two connected regions'), caption(result, 'Blurred background')]
    show('lab5_t10_meanshift_floodfill', tile([shrink(panel, 440) for panel in panels], 2))
    wait()


if __name__ == '__main__':
    main()
