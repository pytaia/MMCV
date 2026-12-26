# Задание 6. Интегральное изображение для прямоугольников под углом 45°.
import cv2
import numpy as np

from common import show, wait, caption, tile


def tilted_integral(image):
    """Таблица сумм в координатах u=x+y, v=x-y+height-1."""
    height, width = image.shape
    side = height + width - 1
    dtype = np.float64 if np.issubdtype(image.dtype, np.floating) else np.int64
    rotated = np.zeros((side + 1, side + 1), dtype=dtype)
    y, x = np.indices(image.shape, sparse=True)
    # Пустые узлы повёрнутой решётки имеют нулевой вклад в сумму.
    rotated[x - y + height, x + y + 1] = image
    return rotated.cumsum(axis=0).cumsum(axis=1)


def tilted_sum(integral, height, vertices):
    """Сумма по четырём вершинам (x, y) в любом порядке, с границей."""
    if len(vertices) != 4:
        raise ValueError('Нужны четыре вершины.')
    side = integral.shape[0] - 1
    width = side + 1 - height
    if any(not (0 <= x < width and 0 <= y < height) for x, y in vertices):
        raise ValueError('Все вершины должны лежать внутри изображения.')
    uv = {(x + y, x - y + height - 1) for x, y in vertices}
    u0, v0 = min(u for u, _ in uv), min(v for _, v in uv)
    u1, v1 = max(u for u, _ in uv), max(v for _, v in uv)
    if len(uv) != 4 or uv != {(u0, v0), (u0, v1), (u1, v0), (u1, v1)}:
        raise ValueError('Вершины должны задавать прямоугольник под углом 45°.')
    return (integral[v1 + 1, u1 + 1] - integral[v0, u1 + 1]
            - integral[v1 + 1, u0] + integral[v0, u0])


def main():
    rng = np.random.default_rng(42)
    gray = rng.integers(10, 241, (150, 210), dtype=np.uint8)
    vertices = [(63, 64), (105, 22), (145, 62), (103, 104)]
    integral = tilted_integral(gray)
    total = tilted_sum(integral, gray.shape[0], vertices)

    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, np.array(vertices, np.int32), 255)
    reference = gray[mask != 0].sum()
    assert total == reference
    print(f'pixels={np.count_nonzero(mask)}, integral={total}, direct={reference}')

    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.polylines(overlay, [np.array(vertices, np.int32)], True, (25, 20, 230), 2)
    panels = [caption(gray, 'Input'), caption(overlay, 'Tilted rectangle')]
    show('lab5_t6_tilted_integral', tile([cv2.resize(panel, None, fx=2, fy=2)
                                          for panel in panels], 2))
    wait()


if __name__ == '__main__':
    main()
