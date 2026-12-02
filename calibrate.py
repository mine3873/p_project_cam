import cv2
import numpy as np

line_laptop = 0.35

laptop_distance = 1.06

WORLD_POINTS = np.array([
    [-0.23 / 2.0, laptop_distance],
    [0.23 / 2.0, laptop_distance],
    [0.23 / 2.0, laptop_distance + 0.35],
    [-0.23 / 2.0, laptop_distance + 0.35]
], dtype=np.float32)

clicked_points = []

def mouse_clickback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((x, y))
        print(f"Clicked point: ({x}, {y})")

cap = cv2.VideoCapture(1)
cv2.namedWindow("Calibration")
cv2.setMouseCallback("Calibration", mouse_clickback)

print(f"Click 4 points")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break
    
    for idx, pt in enumerate(clicked_points):
        cv2.circle(frame, pt, 5, (0, 0, 255), -1)
        cv2.putText(frame, f"P{idx+1}", (pt[0] + 10, pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("Calibration", frame)

    if len(clicked_points) == 4:
        pixel_points = np.array(clicked_points, dtype=np.float32)
        H, status = cv2.findHomography(pixel_points, WORLD_POINTS)
        np.save("homography_matrix.npy", H)
        print(H)
        cv2.waitKey(1500)
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
