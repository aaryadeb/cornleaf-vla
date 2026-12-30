#!/usr/bin/env python3
"""Collect checkerboard photos from the mounted Spinel, hands free. Nothing moves; the arm is not used.

    python3 robot/spinel_capture.py                    # Spinel usb_cam node must be running (/scene_cam/image_raw)

Open http://localhost:8090 (over SSH: ssh -L 8090:localhost:8090 <robot>) and hold the printed board in view.
A photo is saved by itself when all 54 corners are found, the board is still, and the view differs from the saved ones.
The page shows a grid: a cell turns green once a board corner was photographed in it. Aim for the edges and corners of
the image (that is where the lens distortion is) and tilt the board about 30 deg in half of the photos.
Stop with Ctrl-C when it says DONE. Then: python3 robot/spinel_calibrate.py
"""
import argparse
import http.server
import os
import threading
import time

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import Image

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--topic", default="/scene_cam/image_raw")
p.add_argument("--out_dir", default=os.path.join(HERE, "calib_spinel", time.strftime("%Y%m%d_%H%M%S")))
p.add_argument("--port", type=int, default=8090)
p.add_argument("--still_px", type=float, default=0.7, help="largest corner movement (px) that counts as still")
p.add_argument("--still_s", type=float, default=0.5, help="the board must be still this long")
p.add_argument("--new_px", type=float, default=25.0, help="mean corner distance (px) to every saved view")
args = p.parse_args(rospy.myargv()[1:])

BOARD = (9, 6)                                  # inner corners
GRID_W, GRID_H = 8, 6                           # coverage cells (80 x 80 px at 640x480)
NEED_VIEWS, NEED_CELLS, NEED_TILTED = 20, 42, 8
FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
board_3d = np.zeros((54, 1, 3))
board_3d[:, 0, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)

latest = {"msg": None, "jpg": None}             # newest camera message, newest preview picture


def on_image(msg):
    latest["msg"] = msg


def find_corners(gray):
    ok, c = cv2.findChessboardCorners(gray, BOARD, flags=FLAGS)
    if not ok:
        return None
    # Search window under half the smallest corner spacing, or cornerSubPix can jump to a neighbour
    g = c.reshape(6, 9, 2)
    gap = min(np.linalg.norm(np.diff(g, axis=0), axis=-1).min(), np.linalg.norm(np.diff(g, axis=1), axis=-1).min())
    win = int(np.clip(gap / 2 - 1, 2, 7))
    return cv2.cornerSubPix(gray, c, (win, win), (-1, -1), SUBPIX).reshape(-1, 2)


def rough_tilt(corners, w, h):
    """Angle (deg) between the board and the image plane, with a guessed 94 deg lens. Only used for the counter."""
    f = (w / 2) / np.radians(47)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    und = cv2.fisheye.undistortPoints(corners.reshape(-1, 1, 2).astype(np.float64), K, np.zeros(4))
    ok, rvec, _ = cv2.solvePnP(board_3d, und, np.eye(3), None)
    return np.degrees(np.arccos(min(1.0, abs(cv2.Rodrigues(rvec)[0][2, 2])))) if ok else 0.0


def view_distance(a, b):
    """Mean corner distance; the board may be held upside down, which reverses the corner order."""
    return min(np.linalg.norm(a - b, axis=1).mean(), np.linalg.norm(a - b[::-1], axis=1).mean())


class Preview(http.server.BaseHTTPRequestHandler):
    """Serves the preview as an MJPEG stream."""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                jpg = latest["jpg"]
                if jpg is not None:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.1)
        except OSError:                         # browser closed
            pass

    def log_message(self, *a):
        pass


rospy.init_node("spinel_capture", anonymous=True)
rospy.Subscriber(args.topic, Image, on_image, queue_size=1, buff_size=2 ** 24)
server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Preview)
server.daemon_threads = True
threading.Thread(target=server.serve_forever, daemon=True).start()
os.makedirs(args.out_dir, exist_ok=True)
print("saving to", args.out_dir, "| preview: http://localhost:%d" % args.port, flush=True)

saved = []                                      # corners of each saved view
covered = np.zeros((GRID_H, GRID_W), bool)
tilted = 0
still_ref, still_since = None, 0.0              # corners when the board came to rest, and when
flash_until = 0.0
done_told = False
last_msg, last_time = None, time.time()

while not rospy.is_shutdown():
    msg = latest["msg"]
    if msg is None or msg is last_msg:
        if time.time() - last_time > 5:
            print("no new image on %s for 5 s: is the usb_cam node running?" % args.topic, flush=True)
            last_time = time.time()
        time.sleep(0.005)
        continue
    last_msg, last_time = msg, time.time()
    now = last_time
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]
    bgr = np.ascontiguousarray(img[:, :, ::-1] if msg.encoding == "rgb8" else img)
    h, w = bgr.shape[:2]
    corners = find_corners(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    status = "no board"
    if corners is None:
        still_ref = None
    else:
        moved = still_ref is None or np.linalg.norm(corners - still_ref, axis=1).max() > args.still_px
        if moved:
            still_ref, still_since = corners, now
        nearest = min([view_distance(corners, s) for s in saved] or [1e9])
        if nearest < args.new_px:
            status = "already have this view: move or tilt the board"
        elif now - still_since < args.still_s:
            status = "hold still"
        else:
            tilt = rough_tilt(corners, w, h)
            cv2.imwrite(os.path.join(args.out_dir, "view_%02d.png" % len(saved)), bgr)
            saved.append(corners)
            tilted += tilt > 15
            for x, y in corners:
                covered[min(GRID_H - 1, max(0, int(y * GRID_H / h))), min(GRID_W - 1, max(0, int(x * GRID_W / w)))] = True
            flash_until = now + 0.4
            print("saved view %d (tilt ~%.0f deg) | cells %d/%d | tilted %d"
                  % (len(saved), tilt, covered.sum(), covered.size, tilted), flush=True)

    done = len(saved) >= NEED_VIEWS and covered.sum() >= NEED_CELLS and tilted >= NEED_TILTED
    if done and not done_told:
        print("DONE: enough views. Ctrl-C to stop (more views do no harm).", flush=True)
        done_told = True

    # Preview: covered cells green, corners, counters
    show = bgr.copy()
    for r in range(GRID_H):
        for c in range(GRID_W):
            a = (c * w // GRID_W, r * h // GRID_H)
            b = ((c + 1) * w // GRID_W, (r + 1) * h // GRID_H)
            if covered[r, c]:
                show[a[1]:b[1], a[0]:b[0], 1] = np.maximum(show[a[1]:b[1], a[0]:b[0], 1], 170)
            cv2.rectangle(show, a, b, (120, 120, 120), 1)
    if corners is not None:
        cv2.drawChessboardCorners(show, BOARD, corners.reshape(-1, 1, 2).astype(np.float32), True)
    if now < flash_until:
        show[:] = 255
    text = "%sviews %d/%d  cells %d/%d  tilted %d/%d" % ("DONE  " if done else "", len(saved), NEED_VIEWS, covered.sum(),
                                                       NEED_CELLS, tilted, NEED_TILTED)
    cv2.rectangle(show, (0, h - 44), (w, h), (0, 0, 0), -1)
    cv2.putText(show, text, (6, h - 26), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(show, status, (6, h - 8), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    latest["jpg"] = cv2.imencode(".jpg", show)[1].tobytes()

print("%d views in %s" % (len(saved), args.out_dir))
