import cv2

coords = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        coords.append((x, y))
        print(f"Punto {len(coords)}: ({x}, {y})")
        cv2.circle(img, (x, y), 4, (0, 0, 255), -1)
        cv2.imshow("Imagen", img)

img = cv2.imread("corchos.jpeg")   # Cambia por tu imagen
cv2.imshow("Imagen", img)
cv2.setMouseCallback("Imagen", click_event)

print("Haz clic en los puntos de referencia en orden.")
print("Pulsa ESC para salir.")

while True:
    if cv2.waitKey(1) & 0xFF == 27:
        break

cv2.destroyAllWindows()

print("\nCoordenadas finales:")
for c in coords:
    print(c)

