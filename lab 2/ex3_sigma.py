# Упражнение 3
import os

import cv2

from common import DATA, load, show, wait, caption, tile, shrink

img = shrink(load(os.path.join(DATA, 'rocket.jpg')), 400)

# а)
res = []
for s in (1, 4, 6):
    res.append(caption(cv2.GaussianBlur(img, (9, 9), s), f'9x9 s={s}'))
show('ex3a', tile(res, 3))

# б) размер окна подбирается по сигме
res = []
for s in (1, 4, 6):
    k = int(round(s * 6 + 1)) | 1
    res.append(caption(cv2.GaussianBlur(img, (0, 0), s), f'auto {k}x{k} s={s}'))
show('ex3b', tile(res, 3))

c = cv2.GaussianBlur(img, (0, 0), sigmaX=1, sigmaY=9)
d = cv2.GaussianBlur(img, (0, 0), sigmaX=9, sigmaY=1)
e = cv2.GaussianBlur(c, (0, 0), sigmaX=9, sigmaY=1)  # c, потом d
f = cv2.GaussianBlur(img, (9, 9), 0)
show('ex3cdef', tile([caption(c, 'c: sx=1 sy=9'), caption(d, 'd: sx=9 sy=1'),
                      caption(e, 'e: c, then d'), caption(f, 'f: 9x9, s=0')], 2))
print('средняя разница между e и f:', round(cv2.absdiff(e, f).mean(), 1))
wait()
