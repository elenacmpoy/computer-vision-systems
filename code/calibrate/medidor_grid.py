#!/usr/bin/env python

import numpy as np
import cv2 as cv
from umucv.stream import autoStream
from umucv.util  import putText

calibdata = np.loadtxt("calib.txt")
K = calibdata[:9].reshape(3, 3)
D = calibdata[9:]

fx, fy = K[0, 0], K[1, 1]
cx, cy = K[0, 2], K[1, 2]

win = "medidor"
cv.namedWindow(win)

default_fov = 50

cv.createTrackbar("fov", win, default_fov, 80, lambda _: ())
cv.createTrackbar("Z",   win, 30, 290, lambda _: ())
cv.createTrackbar("A",   win,  8,  20, lambda _: ())
cv.createTrackbar("X",   win,  0, 100, lambda _: ())


def project(X, Y, Z, fx, fy, cx, cy):
    u = fx * X / Z + cx
    v = fy * Y / Z + cy
    return u, v


def draw_grid(img, Z, alt, fx, fy, cx, cy, w, h, x_offset=0.0):
    overlay = img.copy()

    half_w_m = w / (2 * fx) * Z
    half_h_m = h / (2 * fy) * Z

    y_top_m = -(cy / fy) * Z
    y_bot_m = ((h - cy) / fy) * Z

    x_left_m  = -(cx / fx) * Z + x_offset
    x_right_m = ((w - cx) / fx) * Z + x_offset

    max_h_m = int(np.ceil(-y_top_m + alt)) + 1
    min_h_m = max(0, int(np.floor(-y_bot_m + alt)))

    for h_m in range(min_h_m, max_h_m + 1):
        Y_cam = alt - h_m
        _, v = project(0, Y_cam, Z, fx, fy, cx, cy)
        v = int(round(v))
        if 0 <= v < h:
            thick = 2 if h_m % 1 == 0 else 1
            color = (255, 255, 255)
            cv.line(overlay, (0, v), (w - 1, v), color, thick)
            putText(overlay, f"{h_m}", (w - 30, v - 2), color=(0, 200, 255))

    x_min = int(np.floor(x_left_m))
    x_max = int(np.ceil(x_right_m))

    for x_m in range(x_min, x_max + 1):
        X_cam = x_m - x_offset
        u, _ = project(X_cam, 0, Z, fx, fy, cx, cy)
        u = int(round(u))
        if 0 <= u < w:
            color = (255, 255, 255)
            cv.line(overlay, (u, 0), (u, h - 1), color, 1)

    horizon_v = int(cy)

    for d in range(1, 60):
        d_m = float(d)
        vg = fy * alt / d_m + cy
        vg = int(round(vg))
        if not (horizon_v < vg < h):
            continue
        color = (180, 180, 180) if d_m % 5 == 0 else (100, 100, 100)
        cv.line(overlay, (0, vg), (w - 1, vg), color, 1)

        for x_m in range(x_min, x_max + 1):
            X_cam = x_m - x_offset
            ug = int(round(fx * X_cam / d_m + cx))
            if not (0 <= ug < w):
                continue
            if d_m + 1 <= 59:
                vg_next = int(round(fy * alt / (d_m + 1) + cy))
                ug_next = int(round(fx * X_cam / (d_m + 1) + cx))
                if horizon_v < vg_next < h and 0 <= ug_next < w:
                    cv.line(overlay, (ug, vg), (ug_next, vg_next), color, 1)

    cv.addWeighted(overlay, 0.5, img, 0.5, 0, img)

    Y_ground = alt
    _, v_base = project(0, Y_ground, Z, fx, fy, cx, cy)
    v_base = int(round(v_base))
    if 0 <= v_base < h:
        cv.line(img, (0, v_base), (w - 1, v_base), (255, 255, 255), 2)

    cv.line(img, (0, int(cy)), (w - 1, int(cy)), (160, 160, 160), 1)

    for h_m in range(min_h_m, max_h_m + 1):
        Y_cam = alt - h_m
        _, v = project(0, Y_cam, Z, fx, fy, cx, cy)
        v = int(round(v))
        if 0 <= v < h:
            putText(img, f"{h_m}", (w - 30, v - 2), color=(0, 200, 255))


mouse_pos = [0, 0]
measure_points = []

def on_mouse(event, x, y, flags, param):
    mouse_pos[0] = x
    mouse_pos[1] = y
    if event == cv.EVENT_LBUTTONDOWN:
        measure_points.append((x, y))
        if len(measure_points) > 2:
            measure_points.pop(0)

cv.setMouseCallback(win, on_mouse)


def pixel_to_meters(u, v, Z, fx, fy, cx, cy):
    X = (u - cx) / fx * Z
    Y = (v - cy) / fy * Z
    return X, Y


first = True

for key, frame in autoStream():
    h, w = frame.shape[:2]

    if first:
        hfov_deg = int(round(np.degrees(2 * np.arctan(w / (2 * fx)))))
        vfov_deg = int(round(np.degrees(2 * np.arctan(h / (2 * fy)))))
        cv.setTrackbarPos("fov", win, hfov_deg)
        first = False

    fov_deg = max(cv.getTrackbarPos("fov", win), 10)
    Z_raw   = max(cv.getTrackbarPos("Z", win), 1)
    A_raw   = max(cv.getTrackbarPos("A", win), 1)
    X_raw   = cv.getTrackbarPos("X", win)

    Z  = Z_raw / 10.0
    alt = A_raw / 10.0
    x_off = (X_raw - 50) / 10.0

    calib_hfov = int(round(np.degrees(2 * np.arctan(w / (2 * fx)))))
    if fov_deg == calib_hfov:
        cur_fx = fx
        cur_fy = fy
    else:
        hfov_rad = np.radians(fov_deg)
        f_pix = (w / 2) / np.tan(hfov_rad / 2)
        cur_fx = f_pix
        cur_fy = f_pix

    draw_grid(frame, Z, alt, cur_fx, cur_fy, cx, cy, w, h, x_off)

    putText(frame, f"FOV={fov_deg:.1f} deg, f={cur_fx:.0f}px ({w}x{h})", (5, 16), color=(0, 255, 0))
    putText(frame, f"Z={Z:.1f} m", (5, 32), color=(0, 255, 0))
    putText(frame, f"alt={alt:.1f} m", (5, 48), color=(0, 255, 0))

    mx, my = mouse_pos
    if 0 <= mx < w and 0 <= my < h:
        b, g, r = frame[my, mx]
        putText(frame, f"(x={mx}, y={my}) ~ R:{r} G:{g} B:{b}",
                (5, h - 8), color=(0, 255, 255))

    for p in measure_points:
        cv.circle(frame, p, 4, (0, 0, 255), -1)

    if len(measure_points) == 2:
        p1, p2 = measure_points
        cv.line(frame, p1, p2, (0, 0, 255), 2)
        X1, Y1 = pixel_to_meters(p1[0], p1[1], Z, cur_fx, cur_fy, cx, cy)
        X2, Y2 = pixel_to_meters(p2[0], p2[1], Z, cur_fx, cur_fy, cx, cy)
        dist_m = np.sqrt((X2 - X1)**2 + (Y2 - Y1)**2)
        if dist_m < 1.0:
            label = f"{dist_m*100:.0f} cm"
        else:
            label = f"{dist_m:.2f} m"
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        putText(frame, label, (mid[0] + 5, mid[1] - 5), color=(0, 0, 255))

    cv.imshow(win, frame)
