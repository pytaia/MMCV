# Упражнение 4
import os

import cv2

from common import DATA, load, show, wait, caption, tile

src1 = load(os.path.join(DATA, 'scene_1.jpg'))
src2 = load(os.path.join(DATA, 'scene_2.jpg'))

# а
diff12 = cv2.absdiff(src1, src2)
show('ex4a_diff12', diff12)
print('diff12: среднее', round(diff12.mean(), 2), 'максимум', diff12.max())

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
cleandiff = cv2.dilate(cv2.erode(diff12, kernel), kernel)   # б
dirtydiff = cv2.erode(cv2.dilate(diff12, kernel), kernel)   # в
show('ex4b_cleandiff', cleandiff)
show('ex4c_dirtydiff', dirtydiff)
print('cleandiff: среднее', round(cleandiff.mean(), 2), 'максимум', cleandiff.max())
print('dirtydiff: среднее', round(dirtydiff.mean(), 2), 'максимум', dirtydiff.max())

x4 = [cv2.convertScaleAbs(im, alpha=4) for im in (diff12, cleandiff, dirtydiff)]
show('ex4_x4', tile([caption(x4[0], 'diff12 x4'), caption(x4[1], 'cleandiff x4'),
                     caption(x4[2], 'dirtydiff x4')], 3))
wait()
