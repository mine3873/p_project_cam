import time
import cv2
import numpy as np
from ultralytics import YOLO
from t0_threadedCamera import (
    ThreadedCamera,
    CAM_0_IDX,
    CAM_1_IDX,
    WIDTH,
    HEIGHT,
    MAX_SYNC_DIFF_MS,
)

NPZ_PATH = "stereo_params.npz"
POSE_MODEL_PATH = "yolov8n-pose.pt"
CONF_THRES = 0.5

MAX_EPI_DIST_PX = 15.0     # 에피폴라 직선 수직 거리 임계값(px)
MAX_REPROJ_ERR_PX = 25.0   # 삼각측량 재투영 오차 임계값(px)

IDX_L_WRIST = 9
IDX_R_WRIST = 10


class KalmanFilter1D:
    def __init__(self, process_noise=1e-3, measurement_noise=0.05, initial_est_error=1.0):
        self.x = None
        self.P = np.eye(2) * initial_est_error
        self.Q = np.eye(2) * process_noise
        self.R = np.array([[measurement_noise]])
        self.H = np.array([[1.0, 0.0]])

    def update(self, measurement_dist, dt):
        if self.x is None:
            self.x = np.array([[measurement_dist], [0.0]])
            return float(self.x[0, 0])

        F = np.array([[1.0, dt], [0.0, 1.0]])

        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + self.Q

        z = np.array([[measurement_dist]])
        y = z - (self.H @ x_pred)

        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        self.x = x_pred + (K @ y)
        self.P = (np.eye(2) - (K @ self.H)) @ P_pred

        return float(self.x[0, 0])


def undistort_pt(uv: tuple[float, float], K: np.ndarray, D: np.ndarray) -> tuple[float, float]:
    pts = np.array([[[uv[0], uv[1]]]], dtype=np.float32)
    undist = cv2.undistortPoints(pts, K, D, P=K)
    return float(undist[0, 0, 0]), float(undist[0, 0, 1])


def epipolar_line_dist_px(
    uv0_undist: tuple[float, float],
    uv1_undist: tuple[float, float],
    F: np.ndarray,
) -> tuple[float, tuple[float, float, float]]:
    """
    Cam0 왜곡보정 점(uv0_undist)에 대응하는 Cam1 에피폴라 직선(a, b, c)과
    Cam1 왜곡보정 점(uv1_undist) 사이의 수직 거리(px)를 반환합니다.
    """
    pt0 = np.array([[[uv0_undist[0], uv0_undist[1]]]], dtype=np.float64)
    # whichImage=1 -> pt0(cam0 기준)에 대응하는 cam1 상의 에피폴라 직선 반환
    lines1 = cv2.computeCorrespondEpilines(pt0, 1, F)
    a, b, c = [float(v) for v in lines1[0, 0]]

    denom = float(np.hypot(a, b))
    if denom < 1e-12:
        return float("inf"), (a, b, c)

    dist_px = abs(a * uv1_undist[0] + b * uv1_undist[1] + c) / denom
    return dist_px, (a, b, c)


def project_xyz(xyz: np.ndarray, P: np.ndarray) -> tuple[float, float]:
    pt_4d = np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64)
    proj = P @ pt_4d
    if abs(proj[2]) < 1e-9:
        return float("inf"), float("inf")
    return float(proj[0] / proj[2]), float(proj[1] / proj[2])


def triangulation_reproj_error(
    xyz: np.ndarray,
    uv0_undist: tuple[float, float],
    uv1_undist: tuple[float, float],
    params: dict,
) -> float:
    p0_x, p0_y = project_xyz(xyz, params["P0"])
    p1_x, p1_y = project_xyz(xyz, params["P1"])
    err0 = np.hypot(p0_x - uv0_undist[0], p0_y - uv0_undist[1])
    err1 = np.hypot(p1_x - uv1_undist[0], p1_y - uv1_undist[1])
    return float(0.5 * (err0 + err1))


def triangulate_from_undistorted(
    uv0_undist: tuple[float, float],
    uv1_undist: tuple[float, float],
    params: dict,
) -> tuple[np.ndarray, float]:
    pts0 = np.array([[uv0_undist[0]], [uv0_undist[1]]], dtype=np.float64)
    pts1 = np.array([[uv1_undist[0]], [uv1_undist[1]]], dtype=np.float64)

    pts_4d = cv2.triangulatePoints(params["P0"], params["P1"], pts0, pts1)
    w = pts_4d[3, 0]
    if abs(w) < 1e-9:
        return np.array([np.inf, np.inf, np.inf]), float("inf")

    pts_3d = (pts_4d[:3, 0] / w).reshape(3)
    reproj_err = triangulation_reproj_error(pts_3d, uv0_undist, uv1_undist, params)
    return pts_3d, reproj_err


def get_wrists_uvs(
    frame: np.ndarray,
    model: YOLO,
    conf_thres: float = CONF_THRES,
) -> dict[str, list[tuple[float, float]]]:
    out = {"left": [], "right": []}
    results = model(frame, classes=[0], conf=conf_thres, verbose=False)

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
                ok_conf = True if confs is None else (float(confs[k_idx]) >= conf_thres)
                if ok_conf and (x > 0.0 or y > 0.0):
                    out[name].append((x, y))

    return out


def compute_multi_wrists_distance(
    wrists0: dict[str, list[tuple[float, float]]],
    wrists1: dict[str, list[tuple[float, float]]],
    params: dict,
    filters: dict[str, KalmanFilter1D],
    dt: float,
    robot_xyz: np.ndarray | None = None,
    max_epi_dist_px: float = MAX_EPI_DIST_PX,
    max_reproj_err_px: float = MAX_REPROJ_ERR_PX,
):
    ref_xyz = np.zeros(3, dtype=np.float64) if robot_xyz is None else np.asarray(robot_xyz, dtype=np.float64)
    F = params["F"]
    candidates = []

    for side in ("left", "right"):
        list0 = wrists0.get(side, [])
        list1 = wrists1.get(side, [])
        if not list0 or not list1:
            continue

        undist0_list = [undistort_pt(uv0, params["K0"], params["D0"]) for uv0 in list0]
        undist1_list = [undistort_pt(uv1, params["K1"], params["D1"]) for uv1 in list1]

        for uv0, u0 in zip(list0, undist0_list):
            for uv1, u1 in zip(list1, undist1_list):
                # 1차 필터링: 에피폴라 직선과의 수직 거리 확인
                epi_dist_px, epi_line = epipolar_line_dist_px(u0, u1, F)
                if epi_dist_px > max_epi_dist_px:
                    continue

                # 2차 검증: 삼각측량 + 재투영 오차 확인
                xyz, reproj_err = triangulate_from_undistorted(u0, u1, params)
                if not np.all(np.isfinite(xyz)) or xyz[2] <= 0.0 or reproj_err > max_reproj_err_px:
                    continue

                raw_dist_m = float(np.linalg.norm(xyz - ref_xyz))
                candidates.append({
                    "side": side,
                    "uv0": uv0,
                    "uv1": uv1,
                    "epi_dist_px": epi_dist_px,
                    "epi_line": epi_line,
                    "reproj_err_px": reproj_err,
                    "xyz": xyz,
                    "raw_dist_m": raw_dist_m,
                })

    if not candidates:
        return [], None

    closest = min(candidates, key=lambda item: item["raw_dist_m"])
    smooth_dist_m = filters["closest"].update(closest["raw_dist_m"], dt)
    if closest["side"] in filters:
        filters[closest["side"]].update(closest["raw_dist_m"], dt)

    closest["smooth_dist_m"] = smooth_dist_m
    return candidates, closest


def main_multiple(robot_xyz: np.ndarray | None = None, draw_epipolar: bool = True):
    params = dict(np.load(NPZ_PATH))
    if "F" not in params:
        raise KeyError("'F' 행렬이 stereo_params.npz에 없습니다. 캘리브레이션 저장 키를 확인해 주세요.")

    model = YOLO(POSE_MODEL_PATH)

    filters = {
        "closest": KalmanFilter1D(process_noise=1e-3, measurement_noise=0.05),
        "left": KalmanFilter1D(process_noise=1e-3, measurement_noise=0.05),
        "right": KalmanFilter1D(process_noise=1e-3, measurement_noise=0.05),
    }

    cam0 = ThreadedCamera(CAM_0_IDX, WIDTH, HEIGHT, name="Cam0")
    cam1 = ThreadedCamera(CAM_1_IDX, WIDTH, HEIGHT, name="Cam1")

    if not cam0.start() or not cam1.start():
        cam0.stop()
        cam1.stop()
        raise RuntimeError("카메라를 열 수 없음.")

    last_seq = (-1, -1)
    prev_t = time.monotonic()

    try:
        while True:
            f0, ts0, seq0 = cam0.get_latest()
            f1, ts1, seq1 = cam1.get_latest()

            if f0 is None or f1 is None:
                time.sleep(0.005)
                continue
            if (seq0, seq1) == last_seq:
                time.sleep(0.002)
                continue
            last_seq = (seq0, seq1)

            now_t = time.monotonic()
            dt = max(now_t - prev_t, 1e-3)
            prev_t = now_t

            dt_ms = abs(ts0 - ts1) * 1000.0
            is_synced = dt_ms <= MAX_SYNC_DIFF_MS

            inf_t0 = time.perf_counter()
            w0s = get_wrists_uvs(f0, model, CONF_THRES)
            w1s = get_wrists_uvs(f1, model, CONF_THRES)
            inf_t1 = time.perf_counter()
            inf_time = (inf_t1 - inf_t0) * 1000.0
            print(f"[inf time] : {inf_time:.1f} ms")


            vis0 = f0.copy()
            vis1 = f1.copy()

            for side, color in (("left", (255, 255, 0)), ("right", (0, 255, 255))):
                for uv in w0s[side]:
                    cv2.circle(vis0, (int(uv[0]), int(uv[1])), 6, color, -1)
                for uv in w1s[side]:
                    cv2.circle(vis1, (int(uv[0]), int(uv[1])), 6, color, -1)

            status = "SYNC OK" if is_synced else "DESYNC"
            if is_synced:
                candidates, closest = compute_multi_wrists_distance(
                    w0s, w1s, params, filters, dt, robot_xyz=robot_xyz
                )
                if closest is not None:
                    if draw_epipolar:
                        a, b, c = closest["epi_line"]
                        w_img = vis1.shape[1]
                        if abs(b) > 1e-6:
                            y_left = int(round(-c / b))
                            y_right = int(round(-(a * (w_img - 1) + c) / b))
                            cv2.line(vis1, (0, y_left), (w_img - 1, y_right), (255, 0, 255), 1)

                    cv2.circle(vis0, (int(closest["uv0"][0]), int(closest["uv0"][1])), 10, (0, 0, 255), 2)
                    cv2.circle(vis1, (int(closest["uv1"][0]), int(closest["uv1"][1])), 10, (0, 0, 255), 2)

                    xyz = closest["xyz"]
                    txt = (
                        f"{status} [{closest['side']}] n={len(candidates)} "
                        f"epi={closest['epi_dist_px']:.1f}px | "
                        f"Raw:{closest['raw_dist_m']:.2f}m | Smooth:{closest['smooth_dist_m']:.2f}m"
                    )
                else:
                    txt = f"{status} | dt:{dt_ms:.1f}ms | no valid wrist pair"
            else:
                txt = f"{status} | dt:{dt_ms:.1f}ms"

            cv2.putText(
                vis0,
                txt,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 0) if is_synced else (0, 0, 255),
                2,
            )

            h = min(vis0.shape[0], vis1.shape[0])
            vis0_r = cv2.resize(vis0, (int(vis0.shape[1] * h / vis0.shape[0]), h))
            vis1_r = cv2.resize(vis1, (int(vis1.shape[1] * h / vis1.shape[0]), h))
            combined = cv2.hconcat([vis0_r, vis1_r])

            cv2.imshow("Stereo YOLO-Pose Epipolar", combined)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cam0.stop()
        cam1.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main_multiple()