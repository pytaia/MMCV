# Упражнение 12
import os

import cv2

from common import DATA, load, show, wait, caption, tile

img = load(os.path.join(DATA, 'rocket.jpg'))
a = img.copy()
b = img.copy()
for i in range(3):
    a = cv2.resize(a, None, fx=0.5, fy=0.5)
    b = cv2.pyrDown(b)

show('ex12a_resize', a)
show('ex12b_pyrdown', b)

a_big = cv2.resize(a, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
b_big = cv2.resize(b, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
show('ex12_compare', tile([caption(a_big, 'resize x3'), caption(b_big, 'pyrDown x3')], 2))

print('размеры:', a.shape[:2], b.shape[:2])
print('средняя разница:', round(cv2.absdiff(a, b).mean(), 1))
wait()
