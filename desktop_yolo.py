import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import uvicorn

app = FastAPI()

POSE_MODEL_PATH = "yolo11n-pose.pt"
CONF_THRES = 0.4
IMGSZ = 320
IDX_L_WRIST = 9
IDX_R_WRIST = 10

# 데스크탑 GPU로 Pose 모델 로드
model = YOLO(POSE_MODEL_PATH).to("cuda")


def extract_wrists(frame: np.ndarray) -> dict[str, list[list[float]]]:
    out = {"left": [], "right": []}
    results = model(frame, classes=[0], conf=CONF_THRES, verbose=False, imgsz=IMGSZ)

    for r in results:
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None or r.keypoints.xy is None:
            continue

        kpts_all = r.keypoints.xy.cpu().numpy()
        confs_all = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None

        for idx in range(len(kpts_all)):
            kpts = kpts_all[idx]
            confs = confs_all[idx] if confs_all is not None else None

            for name, k_idx in (("left", IDX_L_WRIST), ("right", IDX_R_WRIST)):
                x, y = float(kpts[k_idx][0]), float(kpts[k_idx][1])
                ok_conf = True if confs is None else (float(confs[k_idx]) >= CONF_THRES)
                if ok_conf and (x > 0.0 or y > 0.0):
                    out[name].append([x, y])
    return out


@app.post("/pose_stereo")
async def pose_stereo(img0: UploadFile = File(...), img1: UploadFile = File(...)):
    # 두 카메라의 JPEG 바이트를 디코딩
    b0 = await img0.read()
    b1 = await img1.read()
    f0 = cv2.imdecode(np.frombuffer(b0, np.uint8), cv2.IMREAD_COLOR)
    f1 = cv2.imdecode(np.frombuffer(b1, np.uint8), cv2.IMREAD_COLOR)

    if f0 is None or f1 is None:
        return {"w0s": {"left": [], "right": []}, "w1s": {"left": [], "right": []}}

    # YOLO 배치 추론([f0, f1])으로 두 프레임을 한 번에 GPU 연산 처리
    results = model([f0, f1], classes=[0], conf=CONF_THRES, verbose=False, imgsz=IMGSZ)

    parsed = []
    for r in results:
        out = {"left": [], "right": []}
        if r.boxes is not None and len(r.boxes) > 0 and r.keypoints is not None and r.keypoints.xy is not None:
            kpts_all = r.keypoints.xy.cpu().numpy()
            confs_all = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
            for idx in range(len(kpts_all)):
                kpts = kpts_all[idx]
                confs = confs_all[idx] if confs_all is not None else None
                for name, k_idx in (("left", IDX_L_WRIST), ("right", IDX_R_WRIST)):
                    x, y = float(kpts[k_idx][0]), float(kpts[k_idx][1])
                    ok_conf = True if confs is None else (float(confs[k_idx]) >= CONF_THRES)
                    if ok_conf and (x > 0.0 or y > 0.0):
                        out[name].append([x, y])
        parsed.append(out)

    return {"w0s": parsed[0], "w1s": parsed[1]}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)