# Упражнение 5
import os

import cv2

from common import DATA, load, show, wait, caption, tile

THRESH = 25


def cup_mask():
    empty = cv2.cvtColor(load(os.path.join(DATA, 'cup_0.jpg')), cv2.COLOR_BGR2GRAY)
    cup = cv2.cvtColor(load(os.path.join(DATA, 'cup_1.jpg')), cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(empty, cup)
    _, mask = cv2.threshold(diff, THRESH, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return diff, mask, opened


if __name__ == '__main__':
    diff, mask, opened = cup_mask()
    # контур = маска XOR эрозия
    contour = cv2.bitwise_xor(opened, cv2.erode(opened, None))

    show('ex5a_diff', diff)
    show('ex5b_binary', mask)
    show('ex5c_opened', opened)
    show('ex5d_contour', contour)
    show('ex5_all', tile([caption(diff, 'a: diff'), caption(mask, 'b: threshold'),
                          caption(opened, 'c: MORPH_OPEN'), caption(contour, 'd: contour')], 2))
    print('областей после порога:', cv2.connectedComponents(mask)[0] - 1)
    print('областей после открытия:', cv2.connectedComponents(opened)[0] - 1)
    wait()
