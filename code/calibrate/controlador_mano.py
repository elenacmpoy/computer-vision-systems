#!/usr/bin/env python3
import numpy as np
import cv2 as cv
import mediapipe as mp
import os
from umucv.stream import autoStream
from umucv.util   import putText

calib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib.txt")
calibdata  = np.loadtxt(calib_path)
K  = calibdata[:9].reshape(3, 3)
D  = calibdata[9:]
fx, fy = K[0, 0], K[1, 1]
cx, cy = K[0, 2], K[1, 2]

PALM_REAL_M = 0.09

_mp_hands  = mp.solutions.hands
_mp_draw   = mp.solutions.drawing_utils
_mp_styles = mp.solutions.drawing_styles
hands = _mp_hands.Hands(
    model_complexity=1,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)


class EMA:
    def __init__(self, alpha=0.15):
        self.alpha = alpha
        self.val   = None

    def __call__(self, x):
        if self.val is None:
            self.val = float(x)
        else:
            self.val = self.alpha * float(x) + (1.0 - self.alpha) * self.val
        return self.val

    def reset(self):
        self.val = None


ema_dist  = EMA(0.12)
ema_angle = EMA(0.18)
ema_px    = EMA(0.18)
ema_py    = EMA(0.18)
ema_open  = EMA(0.18)


def project(X, Y, Z, fx, fy, cx, cy):
    return fx * X / Z + cx, fy * Y / Z + cy


def draw_grid(img, Z, alt, fx, fy, cx, cy, show_ground):
    h, w = img.shape[:2]
    overlay = img.copy()

    y_top_m = -(cy / fy) * Z
    y_bot_m = ((h - cy) / fy) * Z
    x_left  = -(cx / fx) * Z
    x_right = ((w - cx) / fx) * Z

    max_h = int(np.ceil(-y_top_m + alt)) + 1
    min_h = max(0, int(np.floor(-y_bot_m + alt)))

    for h_m in range(min_h, max_h + 1):
        _, v = project(0, alt - h_m, Z, fx, fy, cx, cy)
        v = int(round(v))
        if 0 <= v < h:
            cv.line(overlay, (0, v), (w - 1, v), (255, 255, 255), 1)

    for x_m in range(int(np.floor(x_left)), int(np.ceil(x_right)) + 1):
        u, _ = project(x_m, 0, Z, fx, fy, cx, cy)
        u = int(round(u))
        if 0 <= u < w:
            cv.line(overlay, (u, 0), (u, h - 1), (255, 255, 255), 1)

    horizon_v = int(cy)
    if show_ground:
        for d in range(1, 60):
            vg = int(round(fy * alt / d + cy))
            if not (horizon_v < vg < h):
                continue
            color = (180, 180, 180) if d % 5 == 0 else (100, 100, 100)
            cv.line(overlay, (0, vg), (w - 1, vg), color, 1)

    cv.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    _, v_base = project(0, alt, Z, fx, fy, cx, cy)
    v_base = int(round(v_base))
    if 0 <= v_base < h:
        cv.line(img, (0, v_base), (w - 1, v_base), (255, 255, 255), 2)
    cv.line(img, (0, int(cy)), (w - 1, int(cy)), (140, 140, 140), 1)

    for h_m in range(min_h, max_h + 1):
        _, v = project(0, alt - h_m, Z, fx, fy, cx, cy)
        v = int(round(v))
        if 0 <= v < h:
            putText(img, f"{h_m}", (w - 30, v - 2), color=(0, 200, 255))


def dof_bar(img, x, y, w_bar, value, vmin, vmax, label, color):
    ratio = np.clip((value - vmin) / (vmax - vmin), 0, 1)
    cv.rectangle(img, (x, y), (x + w_bar, y + 12), (50, 50, 50), -1)
    cv.rectangle(img, (x, y), (x + int(w_bar * ratio), y + 12), color, -1)
    cv.rectangle(img, (x, y), (x + w_bar, y + 12), (200, 200, 200), 1)
    putText(img, label, (x + w_bar + 6, y + 10), color=color)


def draw_orientation(img, center_px, angle_deg, radius):
    rad = np.radians(angle_deg)
    tip = center_px + radius * np.array([np.cos(rad), -np.sin(rad)])
    cv.arrowedLine(img, center_px.astype(int), tip.astype(int),
                   (0, 255, 80), 3, tipLength=0.3)


WIN = "Controlador de mano"
cv.namedWindow(WIN)

no_hand_frames = 0
show_ground    = True
Z_last    = 1.5
alt_last  = 1.0
xoff_last = 0.0

for key, frame in autoStream():
    frame = cv.flip(frame, 1)
    H, W  = frame.shape[:2]

    rgb     = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    results = hands.process(rgb)

    dist_m    = None
    angle_deg = None
    norm_x    = None
    norm_y    = None
    openness  = None

    if results.multi_hand_landmarks:
        no_hand_frames = 0
        lm  = results.multi_hand_landmarks[0]
        pts = np.array([[lm.landmark[k].x * W,
                         lm.landmark[k].y * H] for k in range(21)], dtype=float)

        palm_px = np.linalg.norm(pts[9] - pts[0])
        if palm_px > 5:
            dist_m = ema_dist(fx * PALM_REAL_M / palm_px)

        v_orient  = pts[9] - pts[0]
        angle_deg = ema_angle(np.degrees(np.arctan2(-v_orient[1], v_orient[0])))

        palm_center = np.mean(pts[[0, 5, 9, 13, 17]], axis=0)
        norm_x = ema_px((palm_center[0] / W - 0.5) * 2.0)
        norm_y = ema_py((palm_center[1] / H - 0.5) * 2.0)

        palm_size = np.linalg.norm(pts[5] - pts[0]) + 1e-6
        openness  = ema_open(np.linalg.norm(pts[4] - pts[20]) / palm_size)

        _mp_draw.draw_landmarks(
            frame, lm, _mp_hands.HAND_CONNECTIONS,
            _mp_styles.get_default_hand_landmarks_style(),
            _mp_styles.get_default_hand_connections_style())

        r_vis = int(np.linalg.norm(palm_center - pts[5]))
        cv.circle(frame, palm_center.astype(int), r_vis, (0, 220, 255), 2)
        draw_orientation(frame, palm_center, angle_deg, r_vis)

    else:
        no_hand_frames += 1
        if no_hand_frames > 30:
            for ema in (ema_dist, ema_angle, ema_px, ema_py, ema_open):
                ema.reset()

    if dist_m  is not None: Z_last    = float(np.clip(dist_m,          0.3,  6.0))
    if norm_y  is not None: alt_last  = float(np.clip(1.0 - norm_y * 0.8, 0.2, 2.5))
    if norm_x  is not None: xoff_last = float(np.clip(norm_x * 3.0,  -5.0,  5.0))
    if openness is not None: show_ground = openness > 1.1

    draw_grid(frame, Z_last, alt_last, fx, fy, cx, cy, show_ground)

    bar_x  = 10
    bar_w  = 120
    bar_y0 = H - 130

    putText(frame, "GRADOS DE LIBERTAD", (bar_x, bar_y0 - 8), color=(255, 255, 80))

    dof_bar(frame, bar_x, bar_y0 +  5, bar_w,
            Z_last, 0.3, 6.0,
            f"DOF1 dist  {Z_last:.2f} m", (0, 200, 255))

    dof_bar(frame, bar_x, bar_y0 + 22, bar_w,
            (angle_deg % 360) if angle_deg else 0, 0, 360,
            f"DOF2 angulo {angle_deg:.0f}\xb0" if angle_deg else "DOF2 angulo --",
            (0, 255, 80))

    dof_bar(frame, bar_x, bar_y0 + 39, bar_w,
            norm_x + 1.0 if norm_x is not None else 1.0, 0.0, 2.0,
            f"DOF3 X      {norm_x:+.2f}" if norm_x is not None else "DOF3 X  --",
            (255, 120, 0))

    dof_bar(frame, bar_x, bar_y0 + 56, bar_w,
            alt_last, 0.2, 2.5,
            f"DOF4 alt   {alt_last:.2f} m", (255, 60, 180))

    open_str = ("abierta" if (openness or 0) > 1.1 else "cerrada") if openness else "--"
    dof_bar(frame, bar_x, bar_y0 + 73, bar_w,
            openness if openness else 0.0, 0.0, 2.0,
            f"DOF5 apert  {open_str}", (180, 255, 60))

    if 0 < no_hand_frames < 60:
        putText(frame, "sin mano detectada", (bar_x, bar_y0 - 24), color=(80, 80, 255))

    putText(frame,
            f"Z={Z_last:.2f}m  alt={alt_last:.2f}m  X={xoff_last:+.1f}m"
            + ("  [suelo ON]" if show_ground else "  [suelo OFF]"),
            (5, 16), color=(0, 255, 0))
    putText(frame, "q=salir", (W - 60, H - 10), color=(180, 180, 180))

    cv.imshow(WIN, frame)
    if key in (ord('q'), 27):
        break

hands.close()
cv.destroyAllWindows()
