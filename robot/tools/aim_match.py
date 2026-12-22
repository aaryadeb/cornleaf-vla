import sys, cv2, numpy as np
D = sys.argv[1]; REPO = sys.argv[2]
live = cv2.imread(D + "/live.png", 0)
refs = {"ref12-18": cv2.imread(REPO + "/robot/reference_frames/real_spinel_start39_2026-12-18_aligned.png", 0),
        "demo0049": cv2.imread(D + "/demo0049.png", 0)}
# (name, x0, y0, x1, y1) boxes in the reference; static parts only
boxes = [("gripper", 455, 60, 610, 175), ("door_top", 300, 140, 450, 200), ("lightswitch", 460, 230, 510, 280), ("doorknob", 410, 300, 470, 350)]
for rn, ref in refs.items():
    for name, x0, y0, x1, y1 in boxes:
        t = ref[y0:y1, x0:x1]
        r = cv2.matchTemplate(live, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(r)
        print(f"{rn:9s} {name:11s} live - ref: dx {x - x0:+4d} dy {y - y0:+4d}  score {score:.2f}")
