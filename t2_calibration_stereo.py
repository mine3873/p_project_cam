import glob
import os
import cv2
import numpy as np
from t0_threadedCamera import BOARD_SIZE

SQUARE_SIZE = 0.025          # m (25mm -> 0.025)
IMAGE_DIR = "calib_stereo_sync"
OUT_FILE = "stereo_params.npz"


def main():
    imgs0 = sorted(glob.glob(os.path.join(IMAGE_DIR, "cam0", "*.png")))
    imgs1 = sorted(glob.glob(os.path.join(IMAGE_DIR, "cam1", "*.png")))

    if len(imgs0) == 0 or len(imgs0) != len(imgs1):
        raise RuntimeError("cam0과 cam1 이미지 개수가 맞지 않거나 저장된 이미지가 없습니다.")

    objp = np.zeros((BOARD_SIZE[0] * BOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : BOARD_SIZE[0], 0 : BOARD_SIZE[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    objpoints = []
    imgpoints0 = []
    imgpoints1 = []
    img_size = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for p0, p1 in zip(imgs0, imgs1):
        im0 = cv2.imread(p0)
        im1 = cv2.imread(p1)
        if im0 is None or im1 is None:
            continue

        gray0 = cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY)
        gray1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)

        if img_size is None:
            img_size = gray0.shape[::-1]  # (width, height)

        ret0, c0 = cv2.findChessboardCorners(gray0, BOARD_SIZE, None)
        ret1, c1 = cv2.findChessboardCorners(gray1, BOARD_SIZE, None)

        if ret0 and ret1:
            c0 = cv2.cornerSubPix(gray0, c0, (11, 11), (-1, -1), criteria)
            c1 = cv2.cornerSubPix(gray1, c1, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints0.append(c0)
            imgpoints1.append(c1)

    print(f"[정보] 코너 검출 성공 스테레오 쌍: {len(objpoints)} / {len(imgs0)}")
    if len(objpoints) < 10:
        raise RuntimeError("유효한 스테레오 쌍이 부족합니다. 최소 15~25쌍 이상 확보해 주세요.")

    rms0, K0, D0, _, _ = cv2.calibrateCamera(objpoints, imgpoints0, img_size, None, None)
    rms1, K1, D1, _, _ = cv2.calibrateCamera(objpoints, imgpoints1, img_size, None, None)
    print(f"[단일 RMS] Cam0: {rms0:.4f} px | Cam1: {rms1:.4f} px")

    stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_stereo, K0, D0, K1, D1, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints0,
        imgpoints1,
        K0,
        D0,
        K1,
        D1,
        img_size,
        criteria=stereo_criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

    baseline_m = float(np.linalg.norm(T))
    print(f"[스테레오 RMS] {rms_stereo:.4f} px")
    print(f"[추정 베이스라인 ||T||] {baseline_m:.4f} m ({baseline_m * 100:.2f} cm)")
    print("R:\n", R)
    print("T [m]:\n", T.ravel())

    # 3. Cam0 좌표계 기준 투영 행렬 P0, P1 구성
    P0 = K0 @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P1 = K1 @ np.hstack((R, T))

    np.savez(
        OUT_FILE,
        image_size=np.array(img_size),
        K0=K0,
        D0=D0,
        K1=K1,
        D1=D1,
        R=R,
        T=T,
        E=E,
        F=F,
        P0=P0,
        P1=P1,
    )
    print(f"save '{OUT_FILE}'")


if __name__ == "__main__":
    main()