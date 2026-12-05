#!/usr/bin/env python3
"""Subscribe to /cam2/rgb and save frames as PNGs (for ffmpeg), while also
logging the robot's map-frame pose alongside each saved frame.

Usage:
  record_video.py <out_dir> [max_frames] [poses_csv]
"""
import os
import sys

import rospy
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from PIL import Image as PILImage
import numpy as np

out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/video_frames"
os.makedirs(out_dir, exist_ok=True)
max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 3600
poses_csv = sys.argv[3] if len(sys.argv) > 3 else os.path.join(out_dir, "poses.csv")

frame_count = [0]
pose = {"x": 0.0, "y": 0.0, "has": False}
pose_f = open(poses_csv, "w")
pose_f.write("# frame_idx,map_x,map_y\n")
pose_f.flush()


def odom_cb(msg):
    pose["x"] = msg.pose.pose.position.x
    pose["y"] = msg.pose.pose.position.y
    pose["has"] = True


def cb(msg):
    if frame_count[0] >= max_frames:
        return
    h, w = msg.height, msg.width
    if msg.encoding == "rgb8":
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
    elif msg.encoding == "bgr8":
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)[:, :, ::-1]
    else:
        return
    PILImage.fromarray(arr).save(os.path.join(out_dir, f"frame_{frame_count[0]:06d}.png"))
    pose_f.write("%d,%.6f,%.6f\n" % (frame_count[0], pose["x"], pose["y"]))
    pose_f.flush()
    frame_count[0] += 1
    if frame_count[0] % 60 == 0:
        print(f"  saved {frame_count[0]} frames", flush=True)


rospy.init_node("video_recorder", anonymous=True)
rospy.Subscriber("/imu/odometry", Odometry, odom_cb, queue_size=1)
rospy.Subscriber("/cam2/rgb", Image, cb, queue_size=1)
print(f"recording to {out_dir}, max {max_frames} frames, poses -> {poses_csv}", flush=True)
rospy.spin()
