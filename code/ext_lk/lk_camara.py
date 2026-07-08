#!/usr/bin/env python3
import cv2 as cv
import numpy as np
import time
from collections import deque
from umucv.stream import autoStream
from umucv.util   import putText

tracks          = []
track_len       = 20
detect_interval = 5

corners_params = dict(maxCorners=500, qualityLevel=0.1, minDistance=10, blockSize=7)
lk_params      = dict(winSize=(15, 15), maxLevel=2,
                      criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))

SMOOTH      = 5
THRESH_PX   = 0.5
MIN_RADIUS  = 30
MIN_POINTS  = 15

buf_vx    = deque(maxlen=SMOOTH)
buf_vy    = deque(maxlen=SMOOTH)
buf_div   = deque(maxlen=SMOOTH)
buf_omega = deque(maxlen=SMOOTH)
buf_fps   = deque(maxlen=20)

prevgray  = None
prev_time = None

for n, (key, frame) in enumerate(autoStream()):
    gray   = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    h, w   = gray.shape
    cx, cy = w / 2.0, h / 2.0

    now = time.time()
    if prev_time is not None:
        dt = now - prev_time
        if dt > 0:
            buf_fps.append(1.0 / dt)
    prev_time = now
    fps = float(np.mean(buf_fps)) if buf_fps else 30.0

    direction = "..."
    omega_deg = 0.0
    vx_s = vy_s = div_s = 0.0

    if tracks:
        p0       = np.float32([t[-1] for t in tracks])
        p1, _, _ = cv.calcOpticalFlowPyrLK(prevgray, gray, p0, None, **lk_params)
        p0r,_, _ = cv.calcOpticalFlowPyrLK(gray, prevgray, p1, None, **lk_params)
        d        = abs(p0 - p0r).reshape(-1, 2).max(axis=1)
        good     = d < 1

        new_tracks = []
        motions    = []
        for t, p_new, ok, p_prev in zip(tracks, p1.reshape(-1, 2), good, p0):
            if not ok:
                continue
            t.append(p_new)
            new_tracks.append(t)
            motions.append((p_prev, p_new))
        tracks = new_tracks

        if len(motions) >= MIN_POINTS:
            vxs = np.array([m[1][0] - m[0][0] for m in motions])
            vys = np.array([m[1][1] - m[0][1] for m in motions])
            xs  = np.array([m[1][0] - cx       for m in motions])
            ys  = np.array([m[1][1] - cy       for m in motions])
            rmag = np.sqrt(xs * xs + ys * ys)

            ok_r = rmag > MIN_RADIUS
            radial = ((vxs * xs + vys * ys) / (rmag + 1e-6))[ok_r] / rmag[ok_r]
            tangen = ((-vxs * ys + vys * xs) / (rmag + 1e-6))[ok_r] / rmag[ok_r]

            vx_med    = float(np.median(vxs))
            vy_med    = float(np.median(vys))
            div_med   = float(np.median(radial)) if radial.size else 0.0
            omega_med = float(np.median(tangen)) if tangen.size else 0.0

            buf_vx.append(vx_med)
            buf_vy.append(vy_med)
            buf_div.append(div_med)
            buf_omega.append(omega_med)

            vx_s    = float(np.mean(buf_vx))
            vy_s    = float(np.mean(buf_vy))
            div_s   = float(np.mean(buf_div))
            omega_s = float(np.mean(buf_omega))

            R_ref       = 300.0
            mag_transl  = float(np.hypot(vx_s, vy_s))
            mag_forward = abs(div_s) * R_ref

            if max(mag_transl, mag_forward) < THRESH_PX:
                direction = "STILL"
            elif mag_forward > mag_transl:
                direction = "FORWARD" if div_s > 0 else "BACKWARD"
            elif abs(vx_s) > abs(vy_s):
                direction = "LEFT" if vx_s > 0 else "RIGHT"
            else:
                direction = "UP"   if vy_s > 0 else "DOWN"

            omega_deg = float(np.degrees(omega_s) * fps)

        cv.polylines(frame, [np.int32(t) for t in tracks], False, (0, 0, 255))
        for t in tracks:
            cv.circle(frame, tuple(np.int32(t[-1])), 2, (0, 0, 255), -1)

    if n % detect_interval == 0:
        mask = np.full_like(gray, 255)
        for x, y in [np.int32(t[-1]) for t in tracks]:
            cv.circle(mask, (x, y), 5, 0, -1)
        corners = cv.goodFeaturesToTrack(gray, mask=mask, **corners_params)
        if corners is not None:
            for [pt] in np.float32(corners):
                tracks.append(deque([pt], maxlen=track_len))

    cv.line(frame, (int(cx) - 10, int(cy)), (int(cx) + 10, int(cy)), (120, 120, 120), 1)
    cv.line(frame, (int(cx), int(cy) - 10), (int(cx), int(cy) + 10), (120, 120, 120), 1)

    if abs(vx_s) + abs(vy_s) > 0.3:
        cv.arrowedLine(frame,
                       (int(cx), int(cy)),
                       (int(cx + vx_s * 12), int(cy + vy_s * 12)),
                       (0, 255, 255), 2, tipLength=0.25)

    if abs(div_s) > 0.0008:
        r = int(np.clip(60 + div_s * 4000, 20, 180))
        col = (0, 220, 0) if div_s > 0 else (0, 100, 255)
        cv.circle(frame, (int(cx), int(cy)), r, col, 2)
        cv.circle(frame, (int(cx), int(cy)), max(5, r - 35), col, 1)

    if abs(omega_deg) > 3.0:
        n_arc = 24
        angle_off = (time.time() * omega_deg) % 360
        for i in range(n_arc):
            a0 = np.radians(angle_off + i * (360.0 / n_arc))
            a1 = np.radians(angle_off + (i + 0.5) * (360.0 / n_arc))
            r1 = 120
            p0_pt = (int(cx + r1 * np.cos(a0)), int(cy + r1 * np.sin(a0)))
            p1_pt = (int(cx + r1 * np.cos(a1)), int(cy + r1 * np.sin(a1)))
            cv.line(frame, p0_pt, p1_pt, (255, 80, 255), 2)

    color_dir = {"FORWARD":  (0, 220, 0),
                 "BACKWARD": (0, 100, 255),
                 "LEFT":     (255, 200, 0),
                 "RIGHT":    (255, 200, 0),
                 "UP":       (255, 200, 0),
                 "DOWN":     (255, 200, 0),
                 "STILL":    (180, 180, 180),
                 "...":      (180, 180, 180)}.get(direction, (255, 255, 255))

    cv.rectangle(frame, (5, 5), (260, 90), (0, 0, 0), -1)
    cv.rectangle(frame, (5, 5), (260, 90), (80, 80, 80), 1)
    putText(frame, f"direccion: {direction}",          (12, 22), color=color_dir)
    putText(frame, f"vel.angular: {omega_deg:+.1f} deg/s", (12, 42), color=(255, 80, 255))
    putText(frame, f"vx={vx_s:+5.1f}  vy={vy_s:+5.1f} px/f", (12, 60), color=(180, 220, 220))
    putText(frame, f"div={div_s:+6.4f}",               (12, 78), color=(180, 220, 220))

    putText(frame, f"{len(tracks)} pts  {fps:.0f} fps", (10, frame.shape[0] - 10),
            color=(180, 180, 180))

    cv.imshow("LK camara - mov + rot", frame)
    prevgray = gray

    if key in (ord('q'), 27):
        break

cv.destroyAllWindows()
