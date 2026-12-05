import cv2
import numpy as np
from ultralytics import YOLO

# 1. 일반 yolov8n.pt 대신 yolov8n-pose.pt 로드 (최초 실행 시 자동 다운로드)
model = YOLO('yolov8n-pose.pt')
H = np.load("homography_matrix.npy")

def pixel_to_world(u, v, H_matrix):
    pixel_pt = np.array([[[u, v]]], dtype=np.float32)
    world_pt = cv2.perspectiveTransform(pixel_pt, H_matrix)
    return float(world_pt[0][0][0]), float(world_pt[0][0][1])

cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, imgsz=640, conf=0.5, verbose=False)

    for r in results:
        # 스켈레톤(뼈대)이 화면에 그려진 프레임 가져오기
        annotated_frame = r.plot()

        # 탐지된 사람의 키포인트가 존재하는 경우
        if r.keypoints is not None and len(r.keypoints.xy) > 0:
            for kpts, confs in zip(r.keypoints.xy, r.keypoints.conf):
                # 15: 왼쪽 발목(Left Ankle), 16: 오른쪽 발목(Right Ankle)
                l_ankle, r_ankle = kpts[15], kpts[16]
                l_conf, r_conf = confs[15], confs[16]

                # 양쪽 발목이 모두 잘 보일 때 -> 두 발목의 중점 사용
                if l_conf > 0.5 and r_conf > 0.5:
                    u = int((l_ankle[0] + r_ankle[0]) / 2)
                    v = int((l_ankle[1] + r_ankle[1]) / 2)
                # 한쪽 발목만 보일 때 -> 보이는 발목 좌표 사용
                elif l_conf > 0.5:
                    u, v = int(l_ankle[0]), int(l_ankle[1])
                elif r_conf > 0.5:
                    u, v = int(r_ankle[0]), int(r_ankle[1])
                else:
                    # 발목이 가려져 안 보이면 다음 프레임으로 패스 (또는 무릎/박스 하단으로 대체 가능)
                    continue

                # 호모그래피 변환으로 실제 미터(m) 좌표 및 거리 계산
                X_m, Y_m = pixel_to_world(u, v, H)
                distance_m = np.hypot(X_m, Y_m)

                # 기준 접지점(발목 중점) 빨간색 점 표시 및 거리 텍스트 출력
                cv2.circle(annotated_frame, (u, v), 7, (0, 0, 255), -1)
                info = f"Pos: ({X_m:.2f}m, {Y_m:.2f}m) | Dist: {distance_m:.2f}m"
                cv2.putText(annotated_frame, info, (u - 80, v - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        frame = annotated_frame

    cv2.imshow("YOLOv8n-Pose Homography Distance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()