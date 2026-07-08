#!/usr/bin/env python3
import numpy as np
import cv2 as cv
import time
from umucv.stream import autoStream
from umucv.util   import putText


def hough_lines(edges, theta_step_deg=1, min_votes=120, nms_window=11):
    H, W = edges.shape
    ys, xs = np.where(edges > 0)

    if len(xs) == 0:
        return [], np.zeros((1, 1), dtype=np.int32)

    thetas = np.deg2rad(np.arange(0, 180, theta_step_deg)).astype(np.float32)
    cos_t  = np.cos(thetas)
    sin_t  = np.sin(thetas)

    rho_max = int(np.ceil(np.hypot(W, H)))
    n_rhos  = 2 * rho_max + 1

    acc = np.zeros((n_rhos, len(thetas)), dtype=np.int32)
    for j in range(len(thetas)):
        rho_j = np.round(xs * cos_t[j] + ys * sin_t[j]).astype(int) + rho_max
        acc[:, j] = np.bincount(rho_j, minlength=n_rhos)

    acc_f    = acc.astype(np.float32)
    max_filt = cv.dilate(acc_f, np.ones((nms_window, nms_window), dtype=np.uint8))
    peaks    = (acc_f == max_filt) & (acc >= min_votes)

    rho_idx, theta_idx = np.where(peaks)
    votes  = acc[rho_idx, theta_idx]
    order  = np.argsort(-votes)
    rho_idx, theta_idx = rho_idx[order], theta_idx[order]

    rhos   = (rho_idx - rho_max).astype(np.float32)
    angles = thetas[theta_idx]

    return list(zip(rhos.tolist(), angles.tolist())), acc


def draw_lines(img, lines, color, thickness=2):
    for rho, theta in lines:
        a, b   = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        x1, y1 = int(x0 + 2000 * (-b)), int(y0 + 2000 * (a))
        x2, y2 = int(x0 - 2000 * (-b)), int(y0 - 2000 * (a))
        cv.line(img, (x1, y1), (x2, y2), color, thickness, cv.LINE_AA)


WIN = "Hough propio vs OpenCV"
cv.namedWindow(WIN)
cv.createTrackbar("canny_low",  WIN,  80, 255, lambda v: None)
cv.createTrackbar("canny_high", WIN, 200, 255, lambda v: None)
cv.createTrackbar("votos",      WIN, 120, 400, lambda v: None)

for key, frame in autoStream():
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    h, w = gray.shape

    low   = cv.getTrackbarPos("canny_low",  WIN)
    high  = max(low + 1, cv.getTrackbarPos("canny_high", WIN))
    votes = max(20, cv.getTrackbarPos("votos", WIN))

    edges = cv.Canny(gray, low, high)

    t0 = time.time()
    my_lines, acc = hough_lines(edges, theta_step_deg=1, min_votes=votes)
    t1 = time.time()
    cv_raw = cv.HoughLines(edges, 1, np.pi / 180, votes)
    t2 = time.time()

    cv_lines = []
    if cv_raw is not None:
        for line in cv_raw:
            cv_lines.append((float(line[0][0]), float(line[0][1])))

    my_view = frame.copy()
    draw_lines(my_view, my_lines, (0, 0, 255), 2)

    cv_view = frame.copy()
    draw_lines(cv_view, cv_lines, (255, 80, 0), 2)

    edges_view = cv.cvtColor(edges, cv.COLOR_GRAY2BGR)

    acc_max  = max(1, int(acc.max()))
    acc_norm = (acc.astype(np.float32) / acc_max * 255).clip(0, 255).astype(np.uint8)
    acc_view = cv.applyColorMap(acc_norm, cv.COLORMAP_INFERNO)
    acc_view = cv.resize(acc_view, (w, h))

    top  = np.hstack([my_view,    cv_view])
    bot  = np.hstack([edges_view, acc_view])
    comp = np.vstack([top, bot])

    putText(comp, f"propio  {len(my_lines):3d} lineas  {(t1 - t0) * 1000:5.1f} ms",
            (10, 22), color=(0, 0, 255))
    putText(comp, f"OpenCV  {len(cv_lines):3d} lineas  {(t2 - t1) * 1000:5.1f} ms",
            (w + 10, 22), color=(255, 80, 0))
    putText(comp, "bordes (Canny)", (10, h + 22), color=(220, 220, 220))
    putText(comp, "acumulador Hough  (eje X: theta 0..180, eje Y: rho)",
            (w + 10, h + 22), color=(220, 220, 220))
    putText(comp, f"canny_low={low}  canny_high={high}  votos>={votes}",
            (10, comp.shape[0] - 10), color=(200, 200, 0))

    cv.imshow(WIN, comp)
    if key in (ord('q'), 27):
        break

cv.destroyAllWindows()
