"""Grab a live /scene_cam frame, save it next to the 2026-12-18 aligned reference and demo 0049 frame 0."""
import sys, numpy as np, cv2, rospy
from sensor_msgs.msg import Image
OUT = sys.argv[1]; REPO = sys.argv[2]
rospy.init_node("aim_check", anonymous=True)
frames = []
for _ in range(5):
    m = rospy.wait_for_message("/scene_cam/image_raw", Image, 5)
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
    frames.append(cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if m.encoding == "rgb8" else a.copy())
live = frames[-1]
ref = cv2.imread(REPO + "/robot/reference_frames/real_spinel_start39_2026-12-18_aligned.png")
d = np.load(REPO + "/robot/demos/real_start39/episode_0049.npz", allow_pickle=True)
demo = cv2.imdecode(np.frombuffer(d["scene_jpg"][0], np.uint8), cv2.IMREAD_COLOR)
cv2.imwrite(OUT + "/live.png", live); cv2.imwrite(OUT + "/demo0049.png", demo)
print("encoding", m.encoding, "live", live.shape, "ref", ref.shape, "demo", demo.shape)
row = np.hstack([cv2.putText(x.copy(), t, (10, 30), 0, 1, (0, 0, 255), 2) for x, t in ((live, "live"), (ref, "ref 12-18"), (demo, "demo0049"))])
cv2.imwrite(OUT + "/side_by_side.png", row)
