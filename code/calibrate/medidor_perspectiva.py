#!/usr/bin/env python3
import numpy as np
import cv2 as cv
import argparse
import sys

parser = argparse.ArgumentParser(description="Medidor de distancias sobre plano con corrección de perspectiva")
parser.add_argument('image',            help='imagen de entrada')
parser.add_argument('refs',             help='archivo de referencias: u v X Y por línea')
parser.add_argument('--units',          default='mm',  help='etiqueta de unidades del mundo real')
parser.add_argument('--rectified',      action='store_true', help='mostrar también la vista rectificada (vista cenital)')
parser.add_argument('--scale',          type=float, default=5.0, help='píxeles por unidad en la vista rectificada')
args = parser.parse_args()

img = cv.imread(args.image)
if img is None:
    print(f"No se pudo cargar la imagen: {args.image}")
    sys.exit(1)
H_img, W_img = img.shape[:2]

pts_img   = []
pts_world = []
with open(args.refs) as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        vals = line.split()
        if len(vals) < 4:
            continue
        pts_img.append([float(vals[0]), float(vals[1])])
        pts_world.append([float(vals[2]), float(vals[3])])

pts_img   = np.array(pts_img,   dtype=np.float32)
pts_world = np.array(pts_world, dtype=np.float32)

if len(pts_img) < 4:
    print("Se necesitan al menos 4 puntos de referencia no colineales")
    sys.exit(1)

H, mask = cv.findHomography(pts_img, pts_world, cv.RANSAC, 3.0)
if H is None:
    print("No se pudo calcular la homografía. Comprueba los puntos de referencia.")
    sys.exit(1)

inliers = int(mask.sum()) if mask is not None else len(pts_img)
print(f"Homografía calculada con {inliers}/{len(pts_img)} puntos inliers")

def to_world(px, py):
    pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
    return cv.perspectiveTransform(pt, H)[0][0]

clicks   = []
measures = []

def on_mouse(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN:
        clicks.append((x, y))
        if len(clicks) == 2:
            w1 = to_world(*clicks[0])
            w2 = to_world(*clicks[1])
            dist = float(np.linalg.norm(w2 - w1))
            measures.append((clicks[0], clicks[1], dist))
            print(f"  distancia: {dist:.2f} {args.units}")
            clicks.clear()

if args.rectified:
    wx = pts_world[:, 0]
    wy = pts_world[:, 1]
    xmin, xmax = wx.min(), wx.max()
    ymin, ymax = wy.min(), wy.max()
    sc = args.scale
    mg = 40
    out_w = int((xmax - xmin) * sc) + 2 * mg
    out_h = int((ymax - ymin) * sc) + 2 * mg
    dst = (pts_world - np.array([xmin, ymin])) * sc + mg
    Hr = cv.findHomography(pts_img, dst.astype(np.float32))[0]
    rect = cv.warpPerspective(img, Hr, (out_w, out_h))
    for (wx_r, wy_r) in pts_world:
        rx = int((wx_r - xmin) * sc + mg)
        ry = int((wy_r - ymin) * sc + mg)
        cv.circle(rect, (rx, ry), 5, (0, 220, 0), -1)
    cv.imshow("Vista rectificada", rect)

base = img.copy()
for (u, v), (wx_r, wy_r) in zip(pts_img, pts_world):
    cv.circle(base, (int(u), int(v)), 7, (0, 220, 0), 2)
    cv.putText(base, f"({wx_r:.0f},{wy_r:.0f})", (int(u) + 8, int(v) - 5),
               cv.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 0), 1)

cv.namedWindow("Medidor perspectiva")
cv.setMouseCallback("Medidor perspectiva", on_mouse)

while True:
    frame = base.copy()

    for (p1, p2, dist) in measures:
        cv.line(frame, p1, p2, (0, 0, 220), 2)
        cv.circle(frame, p1, 5, (0, 0, 220), -1)
        cv.circle(frame, p2, 5, (0, 0, 220), -1)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        label = f"{dist:.1f} {args.units}"
        (tw, th), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv.rectangle(frame, (mid[0]-2, mid[1]-th-2), (mid[0]+tw+2, mid[1]+2), (0,0,0), -1)
        cv.putText(frame, label, mid, cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)

    if clicks:
        cv.circle(frame, clicks[0], 6, (255, 140, 0), -1)

    cv.putText(frame, "Click 2 puntos para medir  |  z=deshacer  c=limpiar  q=salir",
               (8, H_img - 10), cv.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    cv.imshow("Medidor perspectiva", frame)
    key = cv.waitKey(20) & 0xFF
    if key in (ord('q'), 27):
        break
    elif key == ord('z') and measures:
        measures.pop()
    elif key == ord('c'):
        measures.clear()
        clicks.clear()
    elif key == ord('s'):
        cv.imwrite("resultado_perspectiva.png", frame)
        print("Imagen guardada: resultado_perspectiva.png")

cv.destroyAllWindows()
