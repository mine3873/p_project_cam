import os
import time
from t0_threadedCamera import ThreadedCamera, SAVE_DIR, CAM_0_IDX, CAM_1_IDX, WIDTH, HEIGHT, MAX_SYNC_DIFF_MS, BOARD_SIZE
import cv2


def main():
    os.makedirs(os.path.join(SAVE_DIR, "cam0"), exist_ok=True)
    os.makedirs(os.path.join(SAVE_DIR, "cam1"), exist_ok=True)

    cam0 = ThreadedCamera(CAM_0_IDX, WIDTH, HEIGHT, name="Cam0")
    cam1 = ThreadedCamera(CAM_1_IDX, WIDTH, HEIGHT, name="Cam1")

    if not cam0.start() or not cam1.start():
        cam0.stop()
        cam1.stop()
        raise RuntimeError("cannot open one or more of camera")

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    last_used_seq = (-1, -1)
    saved_count = 0

    print(f"permitted error: {MAX_SYNC_DIFF_MS:.1f} ms")
    print("Svae: 's', Quit: 'q'")

    

    try:
        while True:
            f0, ts0, seq0 = cam0.get_latest()
            f1, ts1, seq1 = cam1.get_latest()

            if f0 is None or f1 is None:
                time.sleep(0.005)
                continue

            if (seq0, seq1) == last_used_seq:
                time.sleep(0.002)
                continue
            last_used_seq = (seq0, seq1)

            dt_ms = abs(ts0 - ts1) * 1000.0
            is_synced = dt_ms <= MAX_SYNC_DIFF_MS

            gray0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
            gray1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)

            found0, corners0 = cv2.findChessboardCorners(gray0, BOARD_SIZE, None)
            found1, corners1 = cv2.findChessboardCorners(gray1, BOARD_SIZE, None)

            vis0 = f0.copy()
            vis1 = f1.copy()

            if found0:
                corners0 = cv2.cornerSubPix(gray0, corners0, (11, 11), (-1, -1), criteria)
                cv2.drawChessboardCorners(vis0, BOARD_SIZE, corners0, found0)
            if found1:
                corners1 = cv2.cornerSubPix(gray1, corners1, (11, 11), (-1, -1), criteria)
                cv2.drawChessboardCorners(vis1, BOARD_SIZE, corners1, found1)

            sync_label = "SYNC OK" if is_synced else "DESYNC"
            color = (0, 255, 0) if is_synced else (0, 0, 255)
            info_text = f"{sync_label} | dt: {dt_ms:.1f}ms | Saved: {saved_count} | C0:{found0} C1:{found1}"
            cv2.putText(vis0, info_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

            h = min(vis0.shape[0], vis1.shape[0])
            vis0_r = cv2.resize(vis0, (int(vis0.shape[1] * h / vis0.shape[0]), h))
            vis1_r = cv2.resize(vis1, (int(vis1.shape[1] * h / vis1.shape[0]), h))
            combined = cv2.hconcat([vis0_r, vis1_r])

            cv2.imshow("Threaded Stereo Sync & Calibration Capture", combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                if not is_synced:
                    print(f"sync error ({dt_ms:.1f} ms) is over ({MAX_SYNC_DIFF_MS} ms)")
                elif not (found0 and found1):
                    print("양쪽 카메라 모두에서 체커보드 코너가 검출되어야 저장됨")
                else:
                    idx_str = f"{saved_count:03d}"
                    cv2.imwrite(os.path.join(SAVE_DIR, "cam0", f"{idx_str}.png"), f0)
                    cv2.imwrite(os.path.join(SAVE_DIR, "cam1", f"{idx_str}.png"), f1)
                    saved_count += 1
                    print(f"[완료] 쌍 #{saved_count:03d} (dt = {dt_ms:.2f} ms)")
    finally:
        cam0.stop()
        cam1.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()