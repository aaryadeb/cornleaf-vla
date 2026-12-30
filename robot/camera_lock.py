#!/usr/bin/env python3
"""Lock exposure and white balance of the Spinel and the wrist D435 for one recording session. Nothing moves.

    python3 robot/camera_lock.py lock night         # settle on auto, then lock both; saves robot/camera_settings/
    python3 robot/camera_lock.py apply              # after a camera restart: set the last saved values again
    python3 robot/camera_lock.py apply <file.json>  # ... or an older set
    python3 robot/camera_lock.py check              # are both cameras still locked at the saved values?
    python3 robot/camera_lock.py auto               # back to automatic

Run "lock" with the arm at #39, the plant in place and nobody in view, once per lighting condition.
Neither camera reports the values its automatic mode picked, so "lock" remembers how warm the automatic picture was,
switches to manual and searches the white balance that gives the same colour and the gain that gives a fixed brightness.
Exposure is a multiple of 1/120 s, so 60 Hz room lights do not flicker, and at most 1/60 s (scene) or 1/40 s (wrist), to limit motion blur.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import rospy
from dynamic_reconfigure.client import Client
from sensor_msgs.msg import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "camera_settings")
CURRENT = os.path.join(FOLDER, "current.json")
SPINEL = "/dev/v4l/by-id/usb-5M_WDR_Camera_5M_WDR_Camera_SN20210707-video-index0"
TOPICS = {"scene": "/scene_cam/image_raw", "wrist": "/camera/color/image_raw"}
# Units of 0.1 ms: 1/40, 1/60, 1/120 s, then shorter ones for daylight (no 60 Hz lights).
# The wrist D435 needs 1/40 s in the evening room light: at 1/60 s it is too dark even at full gain (2026-12-29).
EXPOSURES = {"scene": [166, 83, 42, 21], "wrist": [250, 166, 83, 42, 21]}
# Brightness (median, 0-255) to lock at: the same in every session. The automatic mode is not repeatable (143 and 158
# in the same light, 2026-12-29), and brighter than this washes out the wall behind the gripper in the scene view.
BRIGHTNESS = {"scene": 135, "wrist": 120}
d435 = {"client": None}


def v4l2(*options):
    r = subprocess.run(["v4l2-ctl", "-d", SPINEL] + list(options), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
    if r.returncode != 0:
        raise SystemExit("v4l2-ctl failed: " + r.stdout)
    return r.stdout


def d435_client():
    if d435["client"] is None:
        d435["client"] = Client("/camera/rgb_camera", timeout=10)
    return d435["client"]


def set_auto(cam):
    if cam == "scene":
        v4l2("-c", "exposure_auto=3", "-c", "white_balance_temperature_auto=1", "-c", "gain=64")   # 64 = default; auto keeps the last gain
    else:
        d435_client().update_configuration({"enable_auto_exposure": True, "enable_auto_white_balance": True})


def set_manual(cam, v):
    """v = exposure (0.1 ms), gain, white_balance (K)."""
    if cam == "scene":
        v4l2("-c", "exposure_auto=1", "-c", "white_balance_temperature_auto=0", "-c", "exposure_auto_priority=0")
        v4l2("-c", "exposure_absolute=%d" % v["exposure"], "-c", "gain=%d" % v["gain"],
             "-c", "white_balance_temperature=%d" % v["white_balance"])
    else:
        d435_client().update_configuration({"enable_auto_exposure": False, "enable_auto_white_balance": False})
        d435_client().update_configuration({"exposure": v["exposure"], "gain": v["gain"], "white_balance": v["white_balance"]})


def read_back(cam):
    """The values the camera reports now, plus whether it is really on manual."""
    if cam == "scene":
        out = v4l2("-C", "exposure_auto,white_balance_temperature_auto,exposure_absolute,gain,white_balance_temperature")
        c = dict((a.strip(), int(b)) for a, b in (line.split(":") for line in out.strip().splitlines()))
        return {"manual": c["exposure_auto"] == 1 and c["white_balance_temperature_auto"] == 0,
                "exposure": c["exposure_absolute"], "gain": c["gain"], "white_balance": c["white_balance_temperature"]}
    c = d435_client().get_configuration(timeout=5)
    return {"manual": not c["enable_auto_exposure"] and not c["enable_auto_white_balance"],
            "exposure": int(c["exposure"]), "gain": int(c["gain"]), "white_balance": int(c["white_balance"])}


def picture(cam, frames=8):
    """Mean of the next few frames (RGB, float)."""
    got = []
    sub = rospy.Subscriber(TOPICS[cam], Image, got.append, queue_size=frames, buff_size=2 ** 24)
    t0 = time.time()
    while len(got) < frames and time.time() - t0 < 5:
        time.sleep(0.01)
    sub.unregister()
    if len(got) < frames:
        raise SystemExit("no pictures on %s: is the camera node running?" % TOPICS[cam])
    return np.mean([np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).astype(np.float32) for m in got[:frames]], axis=0)


def look(cam, wait=0.5):
    """(brightness, warmth) of the picture now. Medians, so lamps and the dark arm do not decide."""
    time.sleep(wait)
    img = picture(cam)
    r, g, b = np.median(img.reshape(-1, 3), axis=0)
    return float(r + g + b) / 3, float(np.log(max(r, 1) / max(b, 1)))


def bisect(cam, v, name, lo, hi, step, want, which):
    """Search v[name] so that look()[which] = want. Works whether the picture grows or shrinks with the value."""
    v[name] = lo
    set_manual(cam, v)
    a = look(cam)[which]
    v[name] = hi
    set_manual(cam, v)
    b = look(cam)[which]
    rising = b > a
    while hi - lo > step:
        mid = int(round((lo + hi) / 2.0 / step) * step)
        if mid in (lo, hi):
            break
        v[name] = mid
        set_manual(cam, v)
        if (look(cam)[which] < want) == rising:
            lo = mid
        else:
            hi = mid
    best = None
    for value in (lo, hi):
        v[name] = value
        set_manual(cam, v)
        miss = abs(look(cam)[which] - want)
        if best is None or miss < best[0]:
            best = (miss, value)
    v[name] = best[1]
    set_manual(cam, v)


def lock(cam):
    set_auto(cam)
    time.sleep(4)                                        # let the automatic mode settle
    auto_img = picture(cam)
    auto = look(cam)
    want = (BRIGHTNESS[cam], auto[1])
    for exposure in EXPOSURES[cam]:                           # longest exposure whose picture is not too bright at low gain
        v = {"exposure": exposure, "gain": 0, "white_balance": 4600}
        set_manual(cam, v)
        if look(cam)[0] <= want[0]:
            break
    bisect(cam, v, "white_balance", 2800, 6500, 50, want[1], 1)
    bisect(cam, v, "gain", 0, 128, 1, want[0], 0)
    bisect(cam, v, "white_balance", 2800, 6500, 50, want[1], 1)
    got = look(cam)
    v["auto_brightness"], v["auto_warmth"] = round(auto[0], 1), round(auto[1], 3)
    v["brightness"], v["warmth"] = round(got[0], 1), round(got[1], 3)
    print("%s: exposure %.1f ms, gain %d, white balance %d K | brightness %.0f (want %.0f), warmth %+.3f (auto %+.3f)"
          % (cam, v["exposure"] / 10, v["gain"], v["white_balance"], got[0], want[0], got[1], want[1]))
    if abs(got[0] - want[0]) > 8 or abs(got[1] - want[1]) > 0.05:
        print("  WARNING: %s missed its brightness or colour; look at the check picture" % cam)
    return v, np.hstack([auto_img, picture(cam)])


def check(saved):
    ok = True
    for cam in TOPICS:
        now = read_back(cam)
        same = now["manual"] and all(abs(now[k] - saved[cam][k]) <= 1 for k in ("exposure", "gain", "white_balance"))
        print("%s: %s %s" % (cam, "locked" if same else "NOT at the saved values:", now))
        ok = ok and same
    return ok


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("lock", "apply", "check", "auto"):
        raise SystemExit(__doc__)
    rospy.init_node("camera_lock", anonymous=True)
    if what == "auto":
        for cam in TOPICS:
            set_auto(cam)
        print("both cameras automatic")
    elif what == "lock":
        light = sys.argv[2] if len(sys.argv) > 2 else "unnamed"
        saved = {"light": light, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        rows = []
        cams = ("scene", "wrist")
        for cam, (v, row) in zip(cams, ThreadPoolExecutor(2).map(lock, cams)):       # both cameras at the same time
            saved[cam] = v
            rows.append(row if cam == "scene" else np.hstack([row[::-1, 639::-1], row[::-1, :639:-1]]))
        os.makedirs(FOLDER, exist_ok=True)
        name = os.path.join(FOLDER, time.strftime("%Y-%m-%d_%H%M%S_") + light)
        for path in (name + ".json", CURRENT):
            with open(path, "w") as f:
                json.dump(saved, f, indent=2)
        cv2.imwrite(name + ".jpg", np.vstack(rows).clip(0, 255).astype(np.uint8)[:, :, ::-1])
        print("saved %s.json and .jpg (left automatic, right locked)" % name)
        check(saved)
    else:
        path = sys.argv[2] if len(sys.argv) > 2 else CURRENT
        saved = json.load(open(path))
        if what == "apply":
            for cam in TOPICS:
                set_manual(cam, saved[cam])
            time.sleep(1)
        if not check(saved):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
