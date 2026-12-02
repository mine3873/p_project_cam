import cv2
import time
from ultralytics import YOLO
import numpy as np
from kalman_filter import KalmanFilter1D

model = YOLO("yolov8n.pt")
#model.export(format="onnx", imgsz=640, half=False, device="cpu")
#onnx_model = YOLO("yolov8n.onnx", task="detect")
model.export(format='openvino')
onnx_model = YOLO('yolov8n_openvino_model/', task='detect')



H = np.load("homography_matrix.npy")
kf = KalmanFilter1D(process_noise=1e-4, measurement_noise=1e-2, initial_est_error=1.0)


print(f"H : {H}")

cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def pixel_to_world(u, v, H):
    pixel_pt = np.array([[[u, v]]], dtype=np.float32)   
    world_pt = cv2.perspectiveTransform(pixel_pt, H) 
    X_m, Y_m = world_pt[0][0]
    return float(X_m), float(Y_m)

prev_time = 0
print("Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    results = onnx_model(frame, imgsz=640, classes=[0], conf=0.5, verbose=False)

    # FPS
    curr_time = time.time()
    dt = max(curr_time - prev_time, 1e-3)  
    prev_time = curr_time

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            u = int((x1 + x2) / 2)
            v = int(y2)

            X_m, Y_m = pixel_to_world(u, v, H)

            distance_m = np.hypot(X_m, Y_m)

            distance_smooth = kf.update(distance_m, dt)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (u, v), 6, (0, 0, 255), -1)

            iinfo = f"Pos: {X_m:.2f}, {Y_m:.2f} | Dist: {distance_smooth:.2f} m | Conf: {conf:.2f}"
            cv2.putText(frame, iinfo, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)


    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

def check_device(model, frame=None):
    if frame is None:
        model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)

    print("device:", model.predictor.device)


