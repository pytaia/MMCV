# Задание 9. Интерактивное удаление людей с помощью GrabCut и inpaint.
import argparse
import os

import cv2
import numpy as np

from common import DATA, SHOW, load, show, wait, caption, tile, shrink

DEFAULT_IMAGE = os.path.join(DATA, 'apollo11.jpg')


def remove_person(image, rect):
    """Сегментирует объект в прямоугольнике (x, y, w, h) и заполняет маску."""
    x, y, width, height = rect
    h, w = image.shape[:2]
    if (width <= 0 or height <= 0 or x < 0 or y < 0 or x + width > w or
            y + height > h or min(width * height, w * h - width * height) < 5):
        raise ValueError('Выделите объект внутри кадра и оставьте часть фона снаружи.')

    labels = np.zeros((h, w), np.uint8)
    background = np.zeros((1, 65), np.float64)
    foreground = np.zeros_like(background)
    cv2.setRNGSeed(0)
    cv2.grabCut(image, labels, rect, background, foreground, 5, cv2.GC_INIT_WITH_RECT)
    person = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    if not person.any():
        raise ValueError('В выделенной области GrabCut не нашёл передний план.')
    mask = cv2.dilate(person.astype(np.uint8) * 255,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    if np.all(mask):
        raise ValueError('Для заполнения маски необходимо оставить часть фона.')
    result = cv2.inpaint(image, mask, 4, cv2.INPAINT_TELEA)
    return result, mask


def remove_people_interactively(image):
    """Последовательно обрабатывает выделенных людей, пока пользователь не отменит выбор."""
    window = 'Select person: Enter applies, c finishes'
    current = image.copy()
    combined_mask = np.zeros(image.shape[:2], np.uint8)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    display = shrink(image, 900)
    cv2.resizeWindow(window, display.shape[1], display.shape[0])
    try:
        while True:
            print('Обведите человека мышью. Enter или пробел — применить, c — закончить.')
            rect = cv2.selectROI(window, current, showCrosshair=True, fromCenter=False)
            if rect[2] == 0 or rect[3] == 0:
                return current, combined_mask
            try:
                current, mask = remove_person(current, rect)
            except ValueError as error:
                print(error)
                continue
            combined_mask |= mask
    finally:
        cv2.destroyWindow(window)


def demo_scene():
    """Две фигуры на фоне с известными значениями, чтобы измерить ошибку."""
    y, x = np.indices((360, 540), dtype=np.float32)
    light = 0.045 * x + 0.065 * y + 3 * np.sin(x / 47)
    wall = np.stack((167 + light, 191 + light, 199 + light), axis=-1)
    ground = np.stack((138 + light, 154 + light, 164 + light), axis=-1)
    background = np.where((y < 238)[..., None], wall, ground).astype(np.uint8)
    image = background.copy()
    for center, top, coat in [(166, 172, (88, 52, 33)), (368, 157, (38, 63, 135))]:
        pants = (45, 37, 34)
        skin = (85, 125, 172)
        cv2.ellipse(image, (center, top + 12), (10, 12), 0, 0, 360, skin, -1)
        cv2.ellipse(image, (center, top + 7), (10, 7), 0, 180, 360, pants, -1)
        cv2.rectangle(image, (center - 13, top + 24), (center + 13, top + 63), coat, -1)
        cv2.line(image, (center - 10, top + 28), (center - 19, top + 58), coat, 8)
        cv2.line(image, (center + 10, top + 28), (center + 19, top + 56), coat, 8)
        cv2.line(image, (center - 7, top + 61), (center - 10, top + 95), pants, 9)
        cv2.line(image, (center + 7, top + 61), (center + 12, top + 95), pants, 9)
        cv2.line(image, (center - 14, top + 96), (center - 7, top + 96), pants, 6)
        cv2.line(image, (center + 10, top + 96), (center + 17, top + 96), pants, 6)
    return image, background, [(139, 165, 55, 111), (341, 150, 55, 111)]


def main():
    parser = argparse.ArgumentParser(description='Удаление людей из изображения')
    parser.add_argument('image', nargs='?')
    parser.add_argument('--rect', nargs=4, type=int, action='append',
                        metavar=('X', 'Y', 'W', 'H'), help='обработать прямоугольник без выбора мышью')
    parser.add_argument('--demo', action='store_true', help='сцена с двумя фигурами')
    args = parser.parse_args()

    rectangles = args.rect
    if args.demo:
        if args.image:
            parser.error('Для --demo путь к изображению не нужен.')
        image, background, demo_rectangles = demo_scene()
        if not SHOW and not rectangles:
            rectangles = demo_rectangles
    else:
        image = load(args.image or DEFAULT_IMAGE)

    if rectangles:
        result = image.copy()
        mask = np.zeros(image.shape[:2], np.uint8)
        for rect in rectangles:
            result, region = remove_person(result, tuple(rect))
            mask |= region
    elif SHOW:
        result, mask = remove_people_interactively(image)
    else:
        parser.error('При NOSHOW=1 укажите хотя бы один --rect X Y W H.')

    print(f'masked={np.count_nonzero(mask)} of {mask.size} pixels')
    assert np.array_equal(result[mask == 0], image[mask == 0])
    suffix = '_demo' if args.demo else ''
    if args.demo:
        truth = np.any(image != background, axis=2)
        recovered = np.count_nonzero(truth & (mask != 0))
        mae = np.abs(result[truth].astype(np.int16) - background[truth]).mean()
        print(f'foreground covered={recovered}/{truth.sum()}, background MAE={mae:.3f}')
    show('lab5_t9_result' + suffix, result)
    show('lab5_t9_grabcut_inpaint' + suffix, tile([
        caption(shrink(image, 410), 'Input'), caption(shrink(mask, 410), 'Inpaint mask'),
        caption(shrink(result, 410), 'Inpaint result')], 3))
    wait()


if __name__ == '__main__':
    main()
