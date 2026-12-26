# Задание 8. Моменты Ху при поворотах, масштабировании и отражении.
import csv
import os

import cv2
import numpy as np

from common import OUT, transform_mask, show, wait, caption, tile


def letter_image(letter):
    size = 320
    mask = np.zeros((size, size), np.uint8)
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 4.8, 24
    (width, height), _ = cv2.getTextSize(letter, font, scale, thickness)
    cv2.putText(mask, letter, ((size - width) // 2, (size + height) // 2),
                font, scale, 255, thickness, cv2.LINE_8)
    return mask


def main():
    variants = [('original', 0, 1), ('rotate_31', 31, 1), ('rotate_90', 90, 1),
                ('scale_0.60', 0, 0.60), ('scale_1.40', 0, 1.40),
                ('rotate_43_scale_0.65', 43, 0.65), ('rotate_-28_scale_1.30', -28, 1.30)]
    rows = []
    for letter in ('F', 'R'):
        original = letter_image(letter)
        images = [(label, transform_mask(original, angle, scale))
                  for label, angle, scale in variants]
        images.append(('mirror', cv2.flip(original, 1)))

        panels = []
        for label, mask in images:
            assert not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
            hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).ravel()
            rows.append([letter, label, *hu])
            print(letter, label, ' '.join(f'{value:+.9e}' for value in hu))
            panels.append(caption(mask, label.replace('_', ' ')))
        show(f'lab6_t8_letter_{letter}', tile(panels, 4))

    with open(os.path.join(OUT, 'lab6_t8_hu.csv'), 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['letter', 'variant', *[f'Hu{i}' for i in range(1, 8)]])
        writer.writerows(rows)
    wait()


if __name__ == '__main__':
    main()
