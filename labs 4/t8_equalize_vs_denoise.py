# Задание 8
import os

import cv2
import numpy as np

from common import DATA, load, show, wait, caption, tile, shrink

gray = cv2.cvtColor(shrink(load(os.path.join(DATA, 'rocket.jpg')), 400), cv2.COLOR_BGR2GRAY)

dark = cv2.convertScaleAbs(gray, alpha=0.35, beta=10)
noise = np.random.default_rng(0).normal(0, 6, dark.shape)
noisy = np.clip(dark + noise, 0, 255).astype(np.uint8)

eq = cv2.equalizeHist(noisy)
den = cv2.fastNlMeansDenoising(noisy, h=10)
den_eq = cv2.equalizeHist(den)

for name, im in [('с шумом', noisy), ('equalizeHist', eq), ('очистка', den), ('очистка + equalize', den_eq)]:
    noise_level = np.std(im.astype(int) - cv2.medianBlur(im, 3))
    print(f'{name}: контраст {im.std():.1f}, шум {noise_level:.1f}')

show('t8', tile([caption(noisy, 'dark + noise'), caption(eq, 'equalizeHist'),
                 caption(den, 'denoise'), caption(den_eq, 'denoise + equalize')], 2))
wait()
