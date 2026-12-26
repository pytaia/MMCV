# Задание 12. Распознавание пяти жестов по фотографиям.
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from common import DATA, OUT, load, outer_contour, show, wait, caption, tile


LABELS = ('palm', 'l', 'fist', 'thumb', 'index')
DEFAULT_DATA = Path(DATA) / 'lab6_gestures'


def prepare_photo(photo):
    smooth = cv2.GaussianBlur(photo, (5, 5), 0)
    _, binary = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return outer_contour(binary)


def sample_contour(contour, count=80):
    points = contour.reshape(-1, 2).astype(np.float32)
    closed = np.vstack((points, points[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.r_[0, lengths.cumsum(dtype=np.float64)]
    samples = np.linspace(0, cumulative[-1], count, endpoint=False)
    points = np.column_stack([np.interp(samples, cumulative, closed[:, axis]) for axis in (0, 1)])
    points -= points.mean(axis=0)
    # Единица масштаба — среднеквадратичное расстояние точек до центра.
    points *= 100 / np.sqrt(np.mean(np.sum(points**2, axis=1)))
    return points.astype(np.float32).reshape(-1, 1, 2)


def read_set(folder):
    photos = [load(str(folder / f'{label}.png'), cv2.IMREAD_GRAYSCALE) for label in LABELS]
    return photos, [prepare_photo(photo) for photo in photos]


def make_panel(photo, contour, title, comparison=None):
    x, y, width, height = cv2.boundingRect(contour)
    pad = 14
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = x + width + pad, y + height + pad
    marked = cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(marked, [contour], 0, (45, 205, 255), 2)
    crop = marked[y0:y1, x0:x1]
    scale = min(210 / crop.shape[1], 135 / crop.shape[0])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    panel = np.full((220, 230, 3), 24, np.uint8)
    x, y = (230 - crop.shape[1]) // 2, 34 + (135 - crop.shape[0]) // 2
    panel[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    if comparison is not None:
        for i, (method, prediction) in enumerate(zip(('Hu I1', 'Context'), comparison)):
            color = (90, 225, 160) if prediction == title else (115, 145, 255)
            cv2.putText(panel, f'{method}: {prediction}', (9, 187 + 24 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.53, color, 1, cv2.LINE_AA)
    return caption(panel, title)


def main():
    parser = argparse.ArgumentParser(description='Сравнение методов распознавания жестов')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA,
                        help='папка с подкаталогами reference и test')
    args = parser.parse_args()
    if not hasattr(cv2, 'createShapeContextDistanceExtractor'):
        parser.error('Для computeDistance() нужна сборка opencv-contrib-python.')
    cv2.setNumThreads(1)
    ref_photos, references = read_set(args.data / 'reference')
    test_photos, queries = read_set(args.data / 'test')
    ref_samples = [sample_contour(contour) for contour in references]
    test_samples = [sample_contour(contour) for contour in queries]

    start = perf_counter()
    hu = np.array([[cv2.matchShapes(contour, ref, cv2.CONTOURS_MATCH_I1, 0)
                    for ref in references] for contour in queries])
    hu_time = 1000 * (perf_counter() - start)

    extractor = cv2.createShapeContextDistanceExtractor(12, 4, 0.2, 2, 3)
    cv2.setRNGSeed(42)
    start = perf_counter()
    context = np.array([[extractor.computeDistance(contour, ref) for ref in ref_samples]
                        for contour in test_samples])
    context_time = 1000 * (perf_counter() - start)
    assert np.isfinite(hu).all() and np.isfinite(context).all()

    predicted_hu = [LABELS[index] for index in hu.argmin(axis=1)]
    predicted_context = [LABELS[index] for index in context.argmin(axis=1)]
    pairs = list(zip(predicted_hu, predicted_context))
    for label, (by_hu, by_context) in zip(LABELS, pairs):
        print(f'{label:5} | matchShapes: {by_hu:5} | shape context: {by_context:5}')
    for name, predicted, time in [('matchShapes', predicted_hu, hu_time),
                                  ('shape context', predicted_context, context_time)]:
        correct = sum(actual == result for actual, result in zip(LABELS, predicted))
        print(f'{name}: {correct}/5, 25 comparisons: {time:.3f} ms')

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'lab6_t12_distances.csv'), 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['query', 'reference', 'matchShapes_I1', 'shape_context'])
        for i, query in enumerate(LABELS):
            for j, reference in enumerate(LABELS):
                writer.writerow([query, reference, hu[i, j], context[i, j]])

    panels = [make_panel(photo, contour, label) for photo, contour, label
              in zip(ref_photos, references, LABELS)]
    panels += [make_panel(photo, contour, label, predictions) for photo, contour, label, predictions
               in zip(test_photos, queries, LABELS, pairs)]
    show('lab6_t12_gestures', tile(panels, 5))
    wait()


if __name__ == '__main__':
    main()
