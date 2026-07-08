#!/usr/bin/env python

import cv2 as cv
import numpy as np
import argparse

from ultralytics import YOLO
from umucv.stream import autoStream
from umucv.util  import putText

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--model', type=str, required=True,
                    help='Path to trained .pt model')
parser.add_argument('--conf', type=float, default=0.4,
                    help='Confidence threshold')
args, _ = parser.parse_known_args()

model = YOLO(args.model)
names = model.names
print(f"[Model] {args.model}")
print(f"[Classes] {names}")

COLORS = [
    (0,255,0), (255,0,0), (0,0,255), (255,255,0),
    (255,0,255), (0,255,255), (128,255,0), (0,128,255)
]

for key, frame in autoStream():
    rgb = frame
    [result] = model(rgb, verbose=False, conf=args.conf)

    for b in result.boxes:
        conf = float(b.conf.cpu().numpy()[0])
        [[x1,y1,x2,y2]] = np.array(b.xyxy.cpu()).astype(int)
        idx = int(b.cls.cpu().numpy()[0])
        color = COLORS[idx % len(COLORS)]
        label = names.get(idx, f"cls_{idx}")

        cv.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        putText(frame, f"{label} {conf:.2f}", (x1+3, y1+14), color=color)

    putText(frame, f"Detections: {len(result.boxes)}", (5, 16), color=(0,255,255))
    cv.imshow("detect", frame)

cv.destroyAllWindows()
