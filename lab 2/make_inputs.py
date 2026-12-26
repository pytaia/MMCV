# Контрольные пары на основе фотографий. Сдвиг камеры и шум заданы программно.
import os
import sys

import cv2
import numpy as np

from common import DATA, load

W, H = 800, 592
rng = np.random.default_rng(42)


def add_noise(image):
    noisy = image.astype(np.float32) + rng.normal(0, 4, image.shape)
    bad = rng.random(image.shape[:2]) < 0.003
    noisy[bad] = rng.integers(0, 256, (bad.sum(), 3))
    return np.clip(noisy, 0, 255).astype(np.uint8)


def center_crop(image):
    height, width = image.shape[:2]
    scale = max(W / width, H / height)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)),
                         interpolation=cv2.INTER_LINEAR)
    y, x = (resized.shape[0] - H) // 2, (resized.shape[1] - W) // 2
    return resized[y:y + H, x:x + W]


def place_mug(background):
    source = load(os.path.join(DATA, 'travel_mug.jpg'))
    mug = cv2.resize(source, (131, 240), interpolation=cv2.INTER_AREA)
    bright = cv2.cvtColor(mug, cv2.COLOR_BGR2GRAY) > 226
    mask = (~bright).astype(np.uint8) * 255
    alpha = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255
    result = background.copy()
    area = result[230:470, 475:606]
    area[:] = np.rint(alpha * mug + (1 - alpha) * area).astype(np.uint8)
    return result


def save(name, image):
    path = os.path.join(DATA, name)
    if os.path.exists(path) and '--force' not in sys.argv:
        return
    if not cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f'Не удалось записать {path}')


def main():
    scene = center_crop(load(os.path.join(DATA, 'bicycle.jpg')))
    transform = np.float32([[1, 0, 0.4], [0, 1, 0.3]])
    shifted = cv2.warpAffine(scene, transform, (W, H), borderMode=cv2.BORDER_REFLECT)
    shifted = cv2.convertScaleAbs(shifted, beta=3)
    save('scene_1.jpg', add_noise(scene))
    save('scene_2.jpg', add_noise(shifted))

    wall = center_crop(load(os.path.join(DATA, 'brick.png')))
    wall = cv2.convertScaleAbs(wall, alpha=0.6, beta=129)
    save('cup_0.jpg', add_noise(wall))
    save('cup_1.jpg', add_noise(place_mug(wall)))


if __name__ == '__main__':
    main()
