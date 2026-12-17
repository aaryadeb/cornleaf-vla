#!/usr/bin/env python3
"""Turn a wide (16:9) scene-camera stream into the 640x480 the bridge and the policy expect.

Stand-in for the Spinel scene camera: the USB webcam shows its full sensor width only at 1280x720.
  bars:   scale to 640x360, black bars of 60 px top and bottom (shapes kept)
  squash: stretch to 640x480 (fills the frame, everything ~25 % narrower)

    python3 robot/scene_cam_convert.py bars      # /scene_cam/image_raw -> /scene_cam/image_640
    python3 robot/real_bridge.py ... --scene_topic /scene_cam/image_640
"""
import argparse

import numpy as np
import rospy
from PIL import Image as PImage
from sensor_msgs.msg import Image

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["bars", "squash"])
p.add_argument("--in_topic", default="/scene_cam/image_raw")
p.add_argument("--out_topic", default="/scene_cam/image_640")
args = p.parse_args(rospy.myargv()[1:])
W, H = 640, 480

rospy.init_node("scene_cam_convert", anonymous=True)
pub = rospy.Publisher(args.out_topic, Image, queue_size=1)


def cb(m):
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
    if m.encoding.lower().startswith("bgr"):
        a = a[:, :, ::-1]
    im = PImage.fromarray(np.ascontiguousarray(a))
    if args.mode == "squash":
        out = np.asarray(im.resize((W, H), PImage.BILINEAR))
    else:
        h = int(round(W * m.height / m.width))          # 360 for 16:9
        out = np.zeros((H, W, 3), np.uint8)
        top = (H - h) // 2
        out[top:top + h] = np.asarray(im.resize((W, h), PImage.BILINEAR))
    o = Image(header=m.header, height=H, width=W, encoding="rgb8", is_bigendian=0, step=W * 3)
    o.data = out.tobytes()
    pub.publish(o)


rospy.Subscriber(args.in_topic, Image, cb, queue_size=1, buff_size=2 ** 24)
rospy.loginfo("scene_cam_convert: %s -> %s (%s)", args.in_topic, args.out_topic, args.mode)
rospy.spin()
