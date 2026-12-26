# Упражнение 9
import os

import cv2

from common import DATA, load, show, wait, caption, tile
from ex5_cup_contour import cup_mask
from ex8_largest_blob import largest_only

src = load(os.path.join(DATA, 'cup_1.jpg'))
street = load(os.path.join(DATA, 'bicycle.jpg'))
street = cv2.resize(street, (src.shape[1], src.shape[0]))

mask, _ = largest_only(cup_mask()[2])
result = cv2.copyTo(src, mask, street.copy())

show('ex9_result', result)
show('ex9_all', tile([caption(src, 'source'), caption(mask, 'mask'),
                      caption(street, 'street'), caption(result, 'copyTo')], 2))
wait()
