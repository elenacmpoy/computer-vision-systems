import cv2
import numpy as np

# --- Matriz intrínseca ---
K = np.array([[536, 0, 309],
              [0, 536, 220],
              [0,   0,   1]], dtype=np.float32)

# --- Distorsión ---
dist = np.array([0.074, -0.287, 0.000, -0.001, 0.212])

# --- Cargar imagen ---
img = cv2.imread("imagen.png")
if img is None:
    raise ValueError("No se pudo cargar la imagen. Revisa el nombre o la ruta.")

# --- Corregir distorsión ---
img = cv2.undistort(img, K, dist)

h, w = img.shape[:2]

# --- Distancia del plano ---
d = float(input("Distancia al plano (m): "))

# --- Parámetros de cuadrícula ---
grid_size = 0.1
num_lines = 10

# --- Generar puntos 3D ---
points_3d = []
for i in range(-num_lines, num_lines+1):
    for j in range(-num_lines, num_lines+1):
        points_3d.append([i*grid_size, j*grid_size, d])

points_3d = np.array(points_3d, dtype=np.float32)

# --- Proyección ---
rvec = np.zeros((3,1))
tvec = np.zeros((3,1))

points_2d, _ = cv2.projectPoints(points_3d, rvec, tvec, K, None)  # sin distorsión

# --- Dibujar ---
for p in points_2d:
    u, v = int(p[0][0]), int(p[0][1])
    if 0 <= u < w and 0 <= v < h:
        cv2.circle(img, (u, v), 2, (0,255,0), -1)

cv2.imshow("medidor", img)
cv2.waitKey(0)

