# Упражнение 1
import os

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, tile, shrink


def default_sigma(k):
    # сигма по умолчанию при sigma = 0
    return 0.3 * ((k - 1) * 0.5 - 1) + 0.8


img = shrink(load(os.path.join(DATA, 'rocket.jpg')), 500)

# а)
blur = {}
res = [caption(img, 'original')]
for k in (3, 5, 9, 11):
    blur[k] = cv2.GaussianBlur(img, (k, k), 0)
    res.append(caption(blur[k], f'{k}x{k}'))
show('ex1a', tile(res, 3))

# б)
twice5 = cv2.GaussianBlur(blur[5], (5, 5), 0)
diff = cv2.absdiff(twice5, blur[11])
show('ex1b', tile([caption(twice5, '5x5 twice'), caption(blur[11], '11x11'),
                   caption(diff * 8, 'diff x8')], 3))

print('sigma 5x5 =', round(default_sigma(5), 2), ', после двух проходов',
      round(np.sqrt(2) * default_sigma(5), 2))
print('sigma 9x9 =', round(default_sigma(9), 2), ', sigma 11x11 =', round(default_sigma(11), 2))
print('средняя разница с 11x11:', round(diff.mean(), 2))
print('средняя разница с 9x9:', round(cv2.absdiff(twice5, blur[9]).mean(), 2))
wait()
