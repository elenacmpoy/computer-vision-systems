#!/usr/bin/env python

import numpy as np
import cv2 as cv
import time
import os
import sys
import argparse
from collections import deque
from datetime import datetime
from io import BytesIO
from threading import Thread

from umucv.stream import autoStream
from umucv.util  import putText

BOT_AVAILABLE = False
Bot = None
USER_ID = None

try:
    from dotenv import load_dotenv
    load_dotenv('token.env')
    from telegram.ext import Updater
    from PIL import Image
    token = os.environ.get('TOKEN')
    uid   = os.environ.get('USER_ID')
    if token and uid:
        Bot = Updater(token).bot
        USER_ID = uid
        BOT_AVAILABLE = True
        print("[Telegram] Bot connected.")
    else:
        print("[Telegram] TOKEN or USER_ID not set in token.env. Notifications disabled.")
except Exception as e:
    print(f"[Telegram] Not available ({e}). Running without notifications.")


YOLO_AVAILABLE = False
yolo_model = None
yolo_labels = {}

try:
    from ultralytics import YOLO
    import yaml
    from umucv.util import check_and_download

    yolo_model = YOLO("yolo11n.pt")
    url = "https://raw.githubusercontent.com/ultralytics/ultralytics/refs/heads/main/ultralytics/cfg/datasets/coco.yaml"
    check_and_download("coco.yaml", url)
    yolo_labels = yaml.safe_load(open("coco.yaml"))['names']
    YOLO_AVAILABLE = True
    print(f"[YOLO] Loaded with {len(yolo_labels)} classes.")
except Exception as e:
    print(f"[YOLO] Not available ({e}). Classification disabled.")

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--category', type=str, default='person',
                    help='Target category for alerts (COCO class name)')
parser.add_argument('--cooldown', type=int, default=30,
                    help='Minimum seconds between alerts')
parser.add_argument('--clip-duration', type=float, default=2.5,
                    help='Duration of saved video clips in seconds')
parser.add_argument('--min-area', type=int, default=1500,
                    help='Minimum contour area for motion detection')
parser.add_argument('--conf', type=float, default=0.4,
                    help='YOLO confidence threshold')
args, _ = parser.parse_known_args()

TARGET_CATEGORY = args.category
COOLDOWN_SEC    = args.cooldown
CLIP_DURATION   = args.clip_duration
MIN_AREA        = args.min_area
CONF_THRESHOLD  = args.conf

bgsub = cv.createBackgroundSubtractorMOG2(
    history=500, varThreshold=40, detectShadows=True
)

roi = None
roi_clicks = []
frame_buffer = deque(maxlen=300)
recording = False
record_start = 0
record_frames = []
last_alert_time = 0
event_count = 0
detected_categories = set()

os.makedirs("motion_clips", exist_ok=True)


def send_telegram_image(frame, caption="Motion detected"):
    if not BOT_AVAILABLE:
        return

    def _send():
        try:
            img_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            image = Image.fromarray(img_rgb, mode='RGB')
            buf = BytesIO()
            image.save(buf, 'JPEG', quality=85)
            buf.seek(0)
            Bot.sendPhoto(chat_id=USER_ID, photo=buf, caption=caption)
            print(f"[Telegram] Sent: {caption}")
        except Exception as e:
            print(f"[Telegram] Send failed: {e}")

    Thread(target=_send, daemon=True).start()


def anonymize_faces(frame, detections):
    for det in detections:
        if det['label'] != 'person':
            continue
        x1, y1, x2, y2 = det['box']
        face_y2 = y1 + int((y2 - y1) * 0.5)
        face_x1 = x1 + int((x2 - x1) * 0.15)
        face_x2 = x2 - int((x2 - x1) * 0.15)
        face_y2 = min(face_y2, frame.shape[0])
        face_x2 = min(face_x2, frame.shape[1])
        face_x1 = max(face_x1, 0)
        y1 = max(y1, 0)
        if face_y2 > y1 and face_x2 > face_x1:
            frame[y1:face_y2, face_x1:face_x2] = 0
    return frame


def classify_roi(frame, rx1, ry1, rx2, ry2):
    if not YOLO_AVAILABLE:
        return [{'label': 'unknown', 'conf': 1.0,
                 'box': (rx1, ry1, rx2, ry2)}]

    rgb = frame
    results = yolo_model(rgb, verbose=False)
    detections = []
    for b in results[0].boxes:
        conf = float(b.conf.cpu().numpy()[0])
        if conf < CONF_THRESHOLD:
            continue
        [[bx1, by1, bx2, by2]] = np.array(b.xyxy.cpu()).astype(int)
        idx = round(b.cls.cpu().numpy()[0])
        label = yolo_labels.get(idx, f"class_{idx}")
        ox1 = max(bx1, rx1)
        oy1 = max(by1, ry1)
        ox2 = min(bx2, rx2)
        oy2 = min(by2, ry2)
        if ox1 < ox2 and oy1 < oy2:
            overlap_area = (ox2 - ox1) * (oy2 - oy1)
            det_area = (bx2 - bx1) * (by2 - by1)
            if overlap_area > 0.3 * det_area:
                detections.append({
                    'label': label,
                    'conf': conf,
                    'box': (int(bx1), int(by1), int(bx2), int(by2))
                })
                detected_categories.add(label)
    return detections


def save_clip(frames, fps, tag):
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"motion_clips/event_{ts}_{tag}.avi"
    fourcc = cv.VideoWriter_fourcc(*'MJPG')
    writer = cv.VideoWriter(path, fourcc, fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    print(f"[Clip] Saved {len(frames)} frames to {path}")
    return path


def on_mouse(event, x, y, flags, param):
    global roi, roi_clicks
    if event == cv.EVENT_LBUTTONDOWN:
        roi_clicks.append((x, y))
        if len(roi_clicks) == 2:
            p1, p2 = roi_clicks
            roi = [min(p1[0], p2[0]), min(p1[1], p2[1]),
                   max(p1[0], p2[0]), max(p1[1], p2[1])]
            roi_clicks.clear()
            print(f"[ROI] Set to {roi}")

win = "motion detector"
cv.namedWindow(win)
cv.setMouseCallback(win, on_mouse)


fps_estimate = 15
prev_time = time.time()
frame_count = 0
live_detections = []
for key, frame in autoStream():
    h, w = frame.shape[:2]
    now = time.time()

    frame_count += 1
    dt = now - prev_time
    if dt > 0:
        fps_estimate = 0.9 * fps_estimate + 0.1 * (1.0 / max(dt, 0.001))
    prev_time = now

    if key == ord('r'):
        roi = None
        print("[ROI] Reset to full frame")
    elif key == ord('c') and detected_categories:
        cats = sorted(detected_categories)
        idx = (cats.index(TARGET_CATEGORY) + 1) % len(cats) if TARGET_CATEGORY in cats else 0
        TARGET_CATEGORY = cats[idx]
        print(f"[Category] Target: {TARGET_CATEGORY}")
    elif key == ord('b'):
        send_telegram_image(frame.copy(), "Manual capture")

    if roi is None:
        rx1, ry1, rx2, ry2 = 0, 0, w, h
    else:
        rx1, ry1, rx2, ry2 = roi

    roi_frame = frame[ry1:ry2, rx1:rx2]

    fgmask = bgsub.apply(roi_frame)
    fgmask = (fgmask == 255).astype(np.uint8) * 255

    kernel = np.ones((7, 7), np.uint8)
    fgmask = cv.dilate(fgmask, kernel, iterations=2)
    fgmask = cv.erode(fgmask, np.ones((5, 5), np.uint8), iterations=1)
    fgmask = cv.medianBlur(fgmask, 5)

    contours, _ = cv.findContours(fgmask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    motion_detected = False
    motion_boxes = []
    for cnt in contours:
        area = cv.contourArea(cnt)
        if area < MIN_AREA:
            continue
        motion_detected = True
        bx, by, bw, bh = cv.boundingRect(cnt)
        motion_boxes.append((bx + rx1, by + ry1, bw, bh))

    frame_buffer.append(frame.copy())

    if motion_detected and not recording:
        recording = True
        record_start = now
        pre_frames = int(fps_estimate * 0.5)
        record_frames = list(frame_buffer)[-pre_frames:]
        print(f"[Motion] Detected! Recording started.")

    if recording:
        record_frames.append(frame.copy())
        elapsed = now - record_start

        if elapsed >= CLIP_DURATION:
            best_frame = record_frames[len(record_frames) // 2]
            detections = classify_roi(best_frame, rx1, ry1, rx2, ry2)

            det_labels = [d['label'] for d in detections]
            target_found = TARGET_CATEGORY in det_labels
            has_person = 'person' in det_labels

            print(f"[Classify] Detected: {det_labels}, target '{TARGET_CATEGORY}': {'YES' if target_found else 'no'}")

            if target_found:
                event_count += 1

                alert_frame = best_frame.copy()
                if has_person:
                    alert_frame = anonymize_faces(alert_frame, detections)

                for det in detections:
                    bx1, by1, bx2, by2 = det['box']
                    color = (0, 0, 255) if det['label'] == TARGET_CATEGORY else (0, 255, 0)
                    cv.rectangle(alert_frame, (bx1, by1), (bx2, by2), color, 2)
                    putText(alert_frame, f"{det['label']} {det['conf']:.2f}",
                            (bx1 + 4, by1 + 15), color=color)

                if has_person:
                    for i, rf in enumerate(record_frames):
                        frame_dets = classify_roi(rf, rx1, ry1, rx2, ry2)
                        record_frames[i] = anonymize_faces(rf, frame_dets)

                clip_path = save_clip(record_frames, fps_estimate, TARGET_CATEGORY)

                if now - last_alert_time >= COOLDOWN_SEC:
                    caption = (f"[Event #{event_count}] {TARGET_CATEGORY} detected\n"
                               f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                               f"Objects: {', '.join(det_labels)}")
                    send_telegram_image(alert_frame, caption)
                    last_alert_time = now
                else:
                    remaining = int(COOLDOWN_SEC - (now - last_alert_time))
                    print(f"[Alert] Cooldown active ({remaining}s remaining)")

            recording = False
            record_frames = []

    display = frame.copy()

    if roi is not None:
        cv.rectangle(display, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
    elif len(roi_clicks) == 1:
        cv.circle(display, roi_clicks[0], 5, (0, 255, 255), -1)

    for (bx, by, bw, bh) in motion_boxes:
        cv.rectangle(display, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)

    status_color = (0, 0, 255) if recording else (0, 255, 0)
    status_text = "REC" if recording else "IDLE"
    putText(display, f"[{status_text}] target: {TARGET_CATEGORY} | events: {event_count}",
            (5, 16), color=status_color)
    putText(display, f"fps: {fps_estimate:.1f} | cooldown: {COOLDOWN_SEC}s | bot: {'ON' if BOT_AVAILABLE else 'OFF'}",
            (5, 32), color=(200, 200, 200))

    if recording:
        if int(now * 4) % 2:
            cv.circle(display, (w - 20, 20), 8, (0, 0, 255), -1)

    mask_small = cv.resize(fgmask, (fgmask.shape[1] // 2, fgmask.shape[0] // 2))
    cv.imshow("mask", mask_small)

    if YOLO_AVAILABLE:
        if frame_count % 3 == 0:
            live_detections = classify_roi(display, rx1, ry1, rx2, ry2)
        for det in live_detections:
            if det['label'] == 'person':
                x1, y1, x2, y2 = det['box']
                face_y2 = y1 + int((y2 - y1) * 0.5)
                face_x1 = x1 + int((x2 - x1) * 0.15)
                face_x2 = x2 - int((x2 - x1) * 0.15)
                face_y2 = min(face_y2, h)
                face_x2 = min(face_x2, w)
                face_x1 = max(face_x1, 0)
                y1c = max(y1, 0)
                if face_y2 > y1c and face_x2 > face_x1:
                    display[y1c:face_y2, face_x1:face_x2] = 0
    cv.imshow(win, display)

print(f"\nTotal events: {event_count}")
cv.destroyAllWindows()
