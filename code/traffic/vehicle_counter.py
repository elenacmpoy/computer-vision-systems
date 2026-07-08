#!/usr/bin/env python

import cv2 as cv
import numpy as np
from datetime import datetime
import csv
import os
import time

from umucv.stream import autoStream
from umucv.util  import putText

DEFAULT_ROI = [0, 170, 704, 340]
DEFAULT_LINE_Y = 260

MIN_AREA       = 800
MAX_MATCH_DIST = 70
MOG2_HISTORY   = 500
MOG2_THRESHOLD = 40

DILATE_KERNEL  = (7, 7)
DILATE_ITERS   = 2
ERODE_KERNEL   = (5, 5)
ERODE_ITERS    = 1

LOG_INTERVAL_SEC = 60


class CentroidTracker:
    def __init__(self, max_disappeared=15, max_distance=MAX_MATCH_DIST):
        self.next_id = 0
        self.objects = {}
        self.prev_objects = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, centroids):
        if len(centroids) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self._deregister(oid)
            return self.objects

        if len(self.objects) == 0:
            for c in centroids:
                self._register(c)
            return self.objects

        obj_ids = list(self.objects.keys())
        obj_cents = np.array(list(self.objects.values()))
        new_cents = np.array(centroids)

        dists = np.linalg.norm(obj_cents[:, None] - new_cents[None, :], axis=2)

        rows = dists.min(axis=1).argsort()
        cols = dists.argmin(axis=1)

        used_rows = set()
        used_cols = set()

        for r in rows:
            c = cols[r]
            if r in used_rows or c in used_cols:
                continue
            if dists[r, c] > self.max_distance:
                continue

            oid = obj_ids[r]
            self.prev_objects[oid] = self.objects[oid]
            self.objects[oid] = tuple(new_cents[c])
            self.disappeared[oid] = 0
            used_rows.add(r)
            used_cols.add(c)

        for r in range(len(obj_ids)):
            if r not in used_rows:
                oid = obj_ids[r]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self._deregister(oid)

        for c_idx in range(len(new_cents)):
            if c_idx not in used_cols:
                self._register(tuple(new_cents[c_idx]))

        return self.objects

    def _register(self, centroid):
        self.objects[self.next_id] = centroid
        self.prev_objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def _deregister(self, oid):
        del self.objects[oid]
        del self.prev_objects[oid]
        del self.disappeared[oid]

    def get_velocity(self, oid):
        if oid in self.prev_objects and oid in self.objects:
            px, py = self.prev_objects[oid]
            cx, cy = self.objects[oid]
            return (cx - px, cy - py)
        return (0, 0)


roi = list(DEFAULT_ROI)
line_y = DEFAULT_LINE_Y
roi_clicks = []

count_left  = 0
count_right = 0
counted_ids = set()

minute_counts = []
interval_left  = 0
interval_right = 0
last_log_time  = time.time()

paused = False


def on_mouse(event, x, y, flags, param):
    global roi, roi_clicks, line_y

    if event == cv.EVENT_LBUTTONDOWN:
        if abs(y - line_y) < 12:
            return
        roi_clicks.append((x, y))
        if len(roi_clicks) == 2:
            x1, y1 = roi_clicks[0]
            x2, y2 = roi_clicks[1]
            roi[:] = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            roi_clicks.clear()

    elif event == cv.EVENT_MOUSEMOVE and (flags & cv.EVENT_FLAG_LBUTTON):
        if roi[1] <= y <= roi[3]:
            line_y = y


win = "vehicle counter"
cv.namedWindow(win)
cv.setMouseCallback(win, on_mouse)

bgsub = cv.createBackgroundSubtractorMOG2(
    history=MOG2_HISTORY,
    varThreshold=MOG2_THRESHOLD,
    detectShadows=True
)

tracker = CentroidTracker(max_disappeared=15, max_distance=MAX_MATCH_DIST)

csv_path = "traffic_log.csv"

def save_csv():
    if not minute_counts:
        return
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "vehicles_left", "vehicles_right"])
        writer.writerows(minute_counts)
    print(f"Saved {len(minute_counts)} records to {csv_path}")


for key, frame in autoStream():
    h, w = frame.shape[:2]

    roi[0] = max(0, roi[0])
    roi[1] = max(0, roi[1])
    roi[2] = min(w, roi[2])
    roi[3] = min(h, roi[3])

    if key == ord('r'):
        roi[:] = list(DEFAULT_ROI)
        print("ROI reset")
    elif key == ord('l'):
        line_y = DEFAULT_LINE_Y
        print("Line reset")
    elif key == ord('p'):
        paused = not paused
        print("Paused" if paused else "Resumed")
    elif key == ord('s'):
        save_csv()

    if paused:
        putText(frame, "PAUSED", (w // 2 - 40, 30), color=(0, 0, 255))
        cv.imshow(win, frame)
        continue

    x1, y1, x2, y2 = roi
    roi_frame = frame[y1:y2, x1:x2]

    fgmask = bgsub.apply(roi_frame)
    fgmask = (fgmask == 255).astype(np.uint8) * 255

    kernel_d = np.ones(DILATE_KERNEL, np.uint8)
    kernel_e = np.ones(ERODE_KERNEL, np.uint8)
    fgmask = cv.dilate(fgmask, kernel_d, iterations=DILATE_ITERS)
    fgmask = cv.erode(fgmask, kernel_e, iterations=ERODE_ITERS)
    fgmask = cv.medianBlur(fgmask, 5)

    contours, _ = cv.findContours(fgmask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    centroids = []
    boxes = []
    for cnt in contours:
        area = cv.contourArea(cnt)
        if area < MIN_AREA:
            continue
        M = cv.moments(cnt)
        if M["m00"] == 0:
            continue
        cx_local = int(M["m10"] / M["m00"])
        cy_local = int(M["m01"] / M["m00"])
        cx_global = cx_local + x1
        cy_global = cy_local + y1
        centroids.append((cx_global, cy_global))

        bx, by, bw, bh = cv.boundingRect(cnt)
        boxes.append((bx + x1, by + y1, bw, bh))

    objects = tracker.update(centroids)

    for oid, (ox, oy) in objects.items():
        if oid in counted_ids:
            continue

        prev = tracker.prev_objects.get(oid)
        if prev is None:
            continue

        px, py = prev
        if (py < line_y <= oy) or (py > line_y >= oy):
            vx, vy = tracker.get_velocity(oid)
            if vx > 0:
                count_right += 1
                interval_right += 1
            elif vx < 0:
                count_left += 1
                interval_left += 1
            else:
                if ox < w // 2:
                    count_left += 1
                    interval_left += 1
                else:
                    count_right += 1
                    interval_right += 1
            counted_ids.add(oid)

    active_ids = set(objects.keys())
    counted_ids &= active_ids

    now = time.time()
    if now - last_log_time >= LOG_INTERVAL_SEC:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        minute_counts.append((ts, interval_left, interval_right))
        print(f"[{ts}] Left: {interval_left}, Right: {interval_right}  (Total: {count_left}/{count_right})")
        interval_left = 0
        interval_right = 0
        last_log_time = now

    cv.rectangle(frame, (roi[0], roi[1]), (roi[2], roi[3]), (255, 255, 0), 1)
    cv.line(frame, (roi[0], line_y), (roi[2], line_y), (0, 255, 255), 2)

    for (bx, by, bw, bh) in boxes:
        cv.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)

    for oid, (ox, oy) in objects.items():
        color = (0, 0, 255) if oid in counted_ids else (255, 0, 0)
        cv.circle(frame, (int(ox), int(oy)), 4, color, -1)
        vx, _ = tracker.get_velocity(oid)
        if abs(vx) > 2:
            arrow_end = (int(ox + vx * 3), int(oy))
            cv.arrowedLine(frame, (int(ox), int(oy)), arrow_end, color, 2, tipLength=0.4)

    putText(frame, f"<< Left: {count_left}", (10, 20), color=(0, 200, 255))
    putText(frame, f"Right: {count_right} >>", (w - 160, 20), color=(0, 200, 255))

    elapsed = now - last_log_time
    putText(frame, f"interval ({int(elapsed)}s): L={interval_left} R={interval_right}",
            (10, h - 10), color=(200, 200, 200))

    mask_show = cv.resize(fgmask, (fgmask.shape[1] // 2, fgmask.shape[0] // 2))
    cv.imshow("mask", mask_show)
    cv.imshow(win, frame)

if interval_left > 0 or interval_right > 0:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    minute_counts.append((ts, interval_left, interval_right))

save_csv()
cv.destroyAllWindows()
