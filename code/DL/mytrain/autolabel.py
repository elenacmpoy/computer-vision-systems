#!/usr/bin/env python

import cv2 as cv
import numpy as np
import os
import argparse
from datetime import datetime

from umucv.stream import autoStream
from umucv.util  import putText

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--classes', type=str, default='objeto',
                    help='Comma-separated class names (e.g. mano,taza,movil)')
parser.add_argument('--outdir', type=str, default='.',
                    help='Base output directory (must contain train/ and val/)')
args, _ = parser.parse_known_args()

CLASS_NAMES = [c.strip() for c in args.classes.split(',')]
BASEDIR = args.outdir

print(f"[Classes] {CLASS_NAMES}")
print(f"[Output]  {BASEDIR}/train/ and {BASEDIR}/val/")

for sub in ['train/images', 'train/labels', 'val/images', 'val/labels']:
    os.makedirs(os.path.join(BASEDIR, sub), exist_ok=True)

current_class = 0
boxes = []
drawing = False
draw_start = None
draw_end = None
frame_count = 0

existing = len(os.listdir(os.path.join(BASEDIR, 'train/images')))
existing += len(os.listdir(os.path.join(BASEDIR, 'val/images')))
N = existing

COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 255, 0), (0, 128, 255),
    (255, 128, 0), (128, 0, 255)
]


def on_mouse(event, x, y, flags, param):
    global drawing, draw_start, draw_end

    if event == cv.EVENT_LBUTTONDOWN:
        drawing = True
        draw_start = (x, y)
        draw_end = (x, y)

    elif event == cv.EVENT_MOUSEMOVE and drawing:
        draw_end = (x, y)

    elif event == cv.EVENT_LBUTTONUP and drawing:
        drawing = False
        draw_end = (x, y)
        x1 = min(draw_start[0], draw_end[0])
        y1 = min(draw_start[1], draw_end[1])
        x2 = max(draw_start[0], draw_end[0])
        y2 = max(draw_start[1], draw_end[1])
        if (x2 - x1) > 10 and (y2 - y1) > 10:
            boxes.append((current_class, x1, y1, x2, y2))
            print(f"  Box: class={current_class} ({CLASS_NAMES[current_class]}) "
                  f"[{x1},{y1}]-[{x2},{y2}]")


win = "autolabel"
cv.namedWindow(win)
cv.setMouseCallback(win, on_mouse)


def save_sample(frame, boxes, split='train'):
    global N
    N += 1
    h, w = frame.shape[:2]

    img_path = os.path.join(BASEDIR, split, 'images', f'{N:04}.jpg')
    lbl_path = os.path.join(BASEDIR, split, 'labels', f'{N:04}.txt')

    cv.imwrite(img_path, frame)

    with open(lbl_path, 'w') as f:
        for (cls, x1, y1, x2, y2) in boxes:
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            f.write(f"{cls} {cx:.5f} {cy:.5f} {bw:.5f} {bh:.5f}\n")

    print(f"[Saved] {split}/{N:04} with {len(boxes)} boxes")


for key, frame in autoStream():
    h, w = frame.shape[:2]
    display = frame.copy()

    if ord('0') <= key <= ord('9'):
        new_cls = key - ord('0')
        if new_cls < len(CLASS_NAMES):
            current_class = new_cls
            print(f"[Class] {current_class}: {CLASS_NAMES[current_class]}")

    elif key == 13:
        save_sample(frame, boxes, 'train')
        boxes.clear()

    elif key == ord('v'):
        save_sample(frame, boxes, 'val')
        boxes.clear()

    elif key == ord('b'):
        save_sample(frame, [], 'train')
        print("  ^ negative sample (no objects)")

    elif key == ord('z') and boxes:
        removed = boxes.pop()
        print(f"[Undo] Removed box class={removed[0]}")

    elif key == ord('x'):
        boxes.clear()
        print("[Clear] All boxes removed")

    elif key == ord('n'):
        boxes.clear()

    for (cls, x1, y1, x2, y2) in boxes:
        color = COLORS[cls % len(COLORS)]
        cv.rectangle(display, (x1, y1), (x2, y2), color, 2)
        label = f"{cls}:{CLASS_NAMES[cls]}" if cls < len(CLASS_NAMES) else str(cls)
        putText(display, label, (x1 + 3, y1 + 14), color=color)

    if drawing and draw_start and draw_end:
        color = COLORS[current_class % len(COLORS)]
        cv.rectangle(display, draw_start, draw_end, color, 1)

    cls_name = CLASS_NAMES[current_class] if current_class < len(CLASS_NAMES) else '?'
    color = COLORS[current_class % len(COLORS)]
    putText(display, f"Class {current_class}: {cls_name}  |  Boxes: {len(boxes)}  |  Saved: {N}",
            (5, 16), color=color)
    putText(display, "ENTER=train V=val B=negative Z=undo X=clear",
            (5, h - 10), color=(180, 180, 180))

    cv.imshow(win, display)

cv.destroyAllWindows()
print(f"\n[Done] Total samples saved: {N}")
