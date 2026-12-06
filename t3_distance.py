from concurrent.futures import ThreadPoolExecutor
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
import requests

SERVER_URL = "http://<데스크탑_TAILSCALE_IP>:8000/pose_stereo"
_session = requests.Session()

IMGSZ = 320
INFER_STRIDE = 2
USE_PARALLEL_POSE = True

NPZ_PATH = "stereo_params.npz"
POSE_MODEL_PATH = "yolo11n-pose.pt"
CONF_THRES = 0.4

MAX_EPI_DIST_PX = 15.0
MAX_REPROJ_ERR_PX = 25.0

IDX_L_WRIST = 9
IDX_R_WRIST = 10

SMOOTHNESS = 0.8


class KalmanFilter1D:
    def __init__(self, process_noise=1e-3, measurement_noise=0.05, initial_est_error=1.0):
        self.x = None
        self.P = np.eye(2) * initial_est_error
        self.Q = np.eye(2) * process_noise
        self.R = np.array([[measurement_noise]])
        self.H = np.array([[1.0, 0.0]])

    def reset(self):
        self.x = None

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

def get_remote_wrists_uvs(
    f0: np.ndarray,
    f1: np.ndarray,
    timeout: float = 0.5,
) -> tuple[dict[str, list[tuple[float, float]]], dict[str, list[tuple[float, float]]]]:
    empty = {"left": [], "right": []}
    ok0, buf0 = cv2.imencode(".jpg", f0, [cv2.IMWRITE_JPEG_QUALITY, 75])
    ok1, buf1 = cv2.imencode(".jpg", f1, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not (ok0 and ok1):
        return empty, empty

    try:
        files = {
            "img0": ("f0.jpg", buf0.tobytes(), "image/jpeg"),
            "img1": ("f1.jpg", buf1.tobytes(), "image/jpeg"),
        }
        res = _session.post(SERVER_URL, files=files, timeout=timeout)
        if res.status_code == 200:
            data = res.json()
            w0s = {k: [(float(x), float(y)) for x, y in v] for k, v in data["w0s"].items()}
            w1s = {k: [(float(x), float(y)) for x, y in v] for k, v in data["w1s"].items()}
            return w0s, w1s
    except requests.exceptions.RequestException:
        pass

    return empty, empty

def undistort_pt(uv: tuple[float, float], K: np.ndarray, D: np.ndarray) -> tuple[float, float]:
    pts = np.array([[[uv[0], uv[1]]]], dtype=np.float32)
    undist = cv2.undistortPoints(pts, K, D, P=K)
    return float(undist[0, 0, 0]), float(undist[0, 0, 1])


def epipolar_line_dist_px(
    uv0_undist: tuple[float, float],
    uv1_undist: tuple[float, float],
    F: np.ndarray,
) -> tuple[float, tuple[float, float, float]]:
    pt0 = np.array([[[uv0_undist[0], uv0_undist[1]]]], dtype=np.float64)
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


def draw_point_marker(img: np.ndarray, uv: tuple[float, float], label: str | None = None, color=(0, 255, 0), radius=7):
    h_img, w_img = img.shape[:2]
    x, y = uv
    if not (np.isfinite(x) and np.isfinite(y)):
        return
    xi, yi = int(round(x)), int(round(y))
    if -2000 <= xi <= w_img + 2000 and -2000 <= yi <= h_img + 2000:
        cv2.circle(img, (xi, yi), radius, color, -1)
        cv2.circle(img, (xi, yi), radius + 3, (255, 255, 255), 1)
        if label:
            cv2.putText(img, label, (xi + 8, yi - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)


def draw_robot_to_wrist_line(
    img: np.ndarray,
    robot_uv: tuple[float, float],
    wrist_uv: tuple[float, float],
    line_color=(0, 165, 255),
    robot_color=(0, 255, 0),
    thickness=2,
):
    h_img, w_img = img.shape[:2]
    rx, ry = robot_uv
    wx, wy = wrist_uv
    if not (np.isfinite(rx) and np.isfinite(ry) and np.isfinite(wx) and np.isfinite(wy)):
        return
    r_pt = (int(round(rx)), int(round(ry)))
    w_pt = (int(round(wx)), int(round(wy)))

    if all(-4000 <= v <= 4000 for v in (r_pt[0], r_pt[1], w_pt[0], w_pt[1])):
        cv2.line(img, r_pt, w_pt, line_color, thickness)
        if 0 <= r_pt[0] < w_img and 0 <= r_pt[1] < h_img:
            draw_point_marker(img, robot_uv, label="Robot", color=robot_color, radius=6)


def build_combined_view(vis0: np.ndarray, vis1: np.ndarray):
    h = min(vis0.shape[0], vis1.shape[0])
    scale0 = h / vis0.shape[0]
    scale1 = h / vis1.shape[0]
    vis0_r = cv2.resize(vis0, (int(round(vis0.shape[1] * scale0)), h))
    vis1_r = cv2.resize(vis1, (int(round(vis1.shape[1] * scale1)), h))
    combined = cv2.hconcat([vis0_r, vis1_r])
    return combined, vis0_r.shape[1], scale0, scale1


def pick_robot_xyz_from_ui(
    cam0: ThreadedCamera,
    cam1: ThreadedCamera,
    params: dict,
    window_name: str = "Stereo YOLO-Pose Epipolar",
) -> np.ndarray | None:
    state = {
        "uv0_orig": None,
        "uv1_orig": None,
        "robot_xyz": None,
        "reproj_err": None,
        "w0_disp": 1,
        "scale0": 1.0,
        "scale1": 1.0,
    }

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        w0_disp = state["w0_disp"]
        if x < w0_disp:
            orig_x = float(x) / state["scale0"]
            orig_y = float(y) / state["scale0"]
            state["uv0_orig"] = (orig_x, orig_y)
        else:
            orig_x = float(x - w0_disp) / state["scale1"]
            orig_y = float(y) / state["scale1"]
            state["uv1_orig"] = (orig_x, orig_y)

        if state["uv0_orig"] is not None and state["uv1_orig"] is not None:
            u0 = undistort_pt(state["uv0_orig"], params["K0"], params["D0"])
            u1 = undistort_pt(state["uv1_orig"], params["K1"], params["D1"])
            xyz, err = triangulate_from_undistorted(u0, u1, params)
            state["robot_xyz"] = xyz
            state["reproj_err"] = err

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            f0, _, _ = cam0.get_latest()
            f1, _, _ = cam1.get_latest()
            if f0 is None or f1 is None:
                time.sleep(0.01)
                continue

            vis0 = f0.copy()
            vis1 = f1.copy()

            if state["uv0_orig"] is not None:
                draw_point_marker(vis0, state["uv0_orig"], label="R0", color=(0, 255, 0), radius=7)
            if state["uv1_orig"] is not None:
                draw_point_marker(vis1, state["uv1_orig"], label="R1", color=(0, 255, 0), radius=7)

            combined, w0_disp, scale0, scale1 = build_combined_view(vis0, vis1)
            state["w0_disp"] = w0_disp
            state["scale0"] = scale0
            state["scale1"] = scale1

            if state["robot_xyz"] is not None and np.all(np.isfinite(state["robot_xyz"])):
                rx, ry, rz = state["robot_xyz"]
                info = (
                    f"Robot XYZ: ({rx:.2f}, {ry:.2f}, {rz:.2f})m err={state['reproj_err']:.1f}px "
                    f"| ENTER/SPACE: Start | R: Reset"
                )
                color = (0, 255, 0)
            else:
                info = "Click Robot Base on Left (Cam0) then Right (Cam1) | R: Reset | Q: Quit"
                color = (0, 255, 255)

            cv2.putText(combined, info, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
            cv2.imshow(window_name, combined)

            key = cv2.waitKey(15) & 0xFF
            if key == ord("q"):
                return None
            elif key == ord("r"):
                state["uv0_orig"] = None
                state["uv1_orig"] = None
                state["robot_xyz"] = None
                state["reproj_err"] = None
            elif key in (13, 32) and state["robot_xyz"] is not None and np.all(np.isfinite(state["robot_xyz"])):
                print(f"[Robot Origin Set] xyz = {state['robot_xyz']} (reproj_err={state['reproj_err']:.2f}px)")
                return state["robot_xyz"]
    finally:
        cv2.setMouseCallback(window_name, lambda *args: None)


def get_wrists_uvs(
    frame: np.ndarray,
    model: YOLO,
    conf_thres: float = CONF_THRES,
    imgsz: int = IMGSZ,
) -> dict[str, list[tuple[float, float]]]:
    out = {"left": [], "right": []}
    results = model(frame, classes=[0], conf=conf_thres, verbose=False, imgsz=imgsz)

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


def draw_epipolar_line(img: np.ndarray, line: tuple[float, float, float], color=(255, 0, 255), thickness=1):
    a, b, c = line
    h_img, w_img = img.shape[:2]

    if abs(b) > 1e-6:
        y0 = int(round(-c / b))
        y1 = int(round(-(a * (w_img - 1) + c) / b))
        cv2.line(img, (0, y0), (w_img - 1, y1), color, thickness)
    elif abs(a) > 1e-6:
        x0 = int(round(-c / a))
        if 0 <= x0 < w_img:
            cv2.line(img, (x0, 0), (x0, h_img - 1), color, thickness)


def compute_multi_wrists_distance(
    wrists0: dict[str, list[tuple[float, float]]],
    wrists1: dict[str, list[tuple[float, float]]],
    params: dict,
    kf: KalmanFilter1D,
    dt: float,
    robot_xyz: np.ndarray | None = None,
    prev_target_key: tuple | None = None,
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
                epi_dist_px, epi_line = epipolar_line_dist_px(u0, u1, F)
                if epi_dist_px > max_epi_dist_px:
                    continue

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
        return [], None, prev_target_key

    closest = min(candidates, key=lambda item: item["raw_dist_m"])
    target_key = (
        closest["side"],
        round(closest["uv0"][0] / 15.0),
        round(closest["uv0"][1] / 15.0),
    )

    if prev_target_key is not None and target_key != prev_target_key:
        kf.reset()

    closest["smooth_dist_m"] = kf.update(closest["raw_dist_m"], dt)
    return candidates, closest, target_key


def main_multiple(
    robot_xyz: np.ndarray | None = None,
    draw_epipolar: bool = True,
    draw_robot_line: bool = True,
):
    params = dict(np.load(NPZ_PATH))
    if "F" not in params:
        raise KeyError("'F' 행렬이 stereo_params.npz에 없습니다. 캘리브레이션 저장 키를 확인.")

    #model = YOLO(POSE_MODEL_PATH)
    kf = KalmanFilter1D(process_noise=1e-3, measurement_noise=0.05)

    cam0 = ThreadedCamera(CAM_0_IDX, WIDTH, HEIGHT, name="Cam0")
    cam1 = ThreadedCamera(CAM_1_IDX, WIDTH, HEIGHT, name="Cam1")

    if not cam0.start() or not cam1.start():
        cam0.stop()
        cam1.stop()
        raise RuntimeError("카메라를 열 수 없음.")

    win_name = "Stereo YOLO-Pose Epipolar"
    if robot_xyz is None:
        robot_xyz = pick_robot_xyz_from_ui(cam0, cam1, params, window_name=win_name)
        if robot_xyz is None:
            cam0.stop()
            cam1.stop()
            cv2.destroyAllWindows()
            return

    robot_xyz = np.asarray(robot_xyz, dtype=np.float64)
    robot_uv0 = project_xyz(robot_xyz, params["P0"])
    robot_uv1 = project_xyz(robot_xyz, params["P1"])

    executor = ThreadPoolExecutor(max_workers=2) if USE_PARALLEL_POSE else None
    last_seq = (-1, -1)
    prev_t = time.monotonic()
    frame_idx = 0
    last_w0s = {"left": [], "right": []}
    last_w1s = {"left": [], "right": []}
    smooth_fps = None
    prev_target_key = None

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

            should_infer = (frame_idx % max(1, INFER_STRIDE) == 0)
            """if should_infer:
                if executor is not None:
                    fut0 = executor.submit(get_wrists_uvs, f0, model, CONF_THRES, IMGSZ)
                    fut1 = executor.submit(get_wrists_uvs, f1, model, CONF_THRES, IMGSZ)
                    w0s = fut0.result()
                    w1s = fut1.result()
                else:
                    w0s = get_wrists_uvs(f0, model, CONF_THRES, IMGSZ)
                    w1s = get_wrists_uvs(f1, model, CONF_THRES, IMGSZ)
                last_w0s, last_w1s = w0s, w1s
            else:
                w0s, w1s = last_w0s, last_w1s"""
            if should_infer:
                w0s, w1s = get_remote_wrists_uvs(f0, f1)
                last_w0s, last_w1s = w0s, w1s
            else:
                w0s, w1s = last_w0s, last_w1s
                
            frame_idx += 1

            vis0 = f0.copy()
            vis1 = f1.copy()

            if draw_robot_line:
                draw_point_marker(vis0, robot_uv0, label="Robot", color=(0, 255, 0), radius=6)
                draw_point_marker(vis1, robot_uv1, label="Robot", color=(0, 255, 0), radius=6)

            for side, color in (("left", (255, 255, 0)), ("right", (0, 255, 255))):
                for uv in w0s[side]:
                    cv2.circle(vis0, (int(uv[0]), int(uv[1])), 6, color, -1)
                for uv in w1s[side]:
                    cv2.circle(vis1, (int(uv[0]), int(uv[1])), 6, color, -1)

            status = "SYNC OK" if is_synced else "DESYNC"
            if is_synced:
                candidates, closest, prev_target_key = compute_multi_wrists_distance(
                    w0s,
                    w1s,
                    params,
                    kf,
                    dt,
                    robot_xyz=robot_xyz,
                    prev_target_key=prev_target_key,
                )
                if closest is not None:
                    if draw_epipolar:
                        draw_epipolar_line(vis1, closest["epi_line"], color=(255, 0, 255), thickness=1)

                    if draw_robot_line:
                        draw_robot_to_wrist_line(
                            vis0,
                            robot_uv0,
                            closest["uv0"],
                            line_color=(0, 165, 255),
                            robot_color=(0, 255, 0),
                            thickness=2,
                        )
                        draw_robot_to_wrist_line(
                            vis1,
                            robot_uv1,
                            closest["uv1"],
                            line_color=(0, 165, 255),
                            robot_color=(0, 255, 0),
                            thickness=2,
                        )

                    cv2.circle(vis0, (int(closest["uv0"][0]), int(closest["uv0"][1])), 10, (0, 0, 255), 2)
                    cv2.circle(vis1, (int(closest["uv1"][0]), int(closest["uv1"][1])), 10, (0, 0, 255), 2)

                    txt = (
                        f"{status} [{closest['side']}] n={len(candidates)} "
                        f"Raw:{closest['raw_dist_m']:.2f}m Smooth:{closest['smooth_dist_m']:.2f}m"
                    )
                else:
                    txt = f"{status} | dt:{dt_ms:.1f}ms | no valid wrist pair"
            else:
                txt = f"{status} | dt:{dt_ms:.1f}ms"

            combined, _, _, _ = build_combined_view(vis0, vis1)

            inst_fps = 1.0 / max(dt, 1e-3)
            smooth_fps = inst_fps if smooth_fps is None else (SMOOTHNESS * smooth_fps + (1 - SMOOTHNESS) * inst_fps)

            hud_txt = f"FPS:{smooth_fps:.1f} ({inst_fps:.1f}) | {txt}"
            cv2.putText(
                combined,
                hud_txt,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0) if is_synced else (0, 0, 255),
                2,
            )

            cv2.imshow(win_name, combined)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        if executor is not None:
            executor.shutdown(wait=False)
        cam0.stop()
        cam1.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main_multiple()