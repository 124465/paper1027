#!/usr/bin/env python3
"""Subscribe to /cam2/rgb and save frames as PNGs for ffmpeg to assemble."""
import rospy, os, sys
from sensor_msgs.msg import Image
from PIL import Image as PILImage
import numpy as np

out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/video_frames"
os.makedirs(out_dir, exist_ok=True)
frame_count = [0]
max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 3600  # 60s @ 60fps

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
    frame_count[0] += 1
    if frame_count[0] % 60 == 0:
        print(f"  saved {frame_count[0]} frames", flush=True)

rospy.init_node("video_recorder", anonymous=True)
rospy.Subscriber("/cam2/rgb", Image, cb, queue_size=1)
print(f"recording to {out_dir}, max {max_frames} frames", flush=True)
rospy.spin()
