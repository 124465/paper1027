#!/usr/bin/env bash
# Record one successful navigation run per environment as an MP4 video.
# Picks goals with highest success rates: easy 10m, medium 10m, hard 30m.
set -e

ROOT=/workspace/Offroad-Nav
VIDEOS="$ROOT/figs/videos"
mkdir -p "$VIDEOS"

source /opt/ros/noetic/setup.bash
source "$ROOT/nav_stack/devel/setup.bash"

kill_stack(){
  pkill -INT -f "[r]un_isaacenv.py" 2>/dev/null; sleep 2
  for p in "[r]un_isaacenv.py" "[b]ridge_node.py" "[r]oslaunch" "[s]tatic_transform_publisher" \
           "[e]levation_mapping_node" "[m]bf_gridmap_nav" "[g]oal_client" "[r]ecord_video"; do
    pkill -9 -f "$p" 2>/dev/null
  done
  sleep 3
}

# goal XY per env
declare -A GX GY
GX[easy]=10.735741716354974;   GY[easy]=-6.221199084140879
GX[medium]=10.735741716354974; GY[medium]=-6.221199084140879
GX[hard]=30.95;                GY[hard]=-13.47

for env in easy medium hard; do
  echo "============================================"
  echo "=== Recording $env ==="
  echo "============================================"

  kill_stack
  rm -rf /tmp/video_frames; mkdir -p /tmp/video_frames

  # 1. Isaac
  cd "$ROOT"
  env -u DISPLAY PYTHONUNBUFFERED=1 nohup ./isaac/python.sh scripts/run_isaacenv.py \
    --stage "assets/$env.usd" --sensor mono > /tmp/isaac.log 2>&1 &
  echo "Isaac starting..."
  for w in $(seq 1 24); do
    sleep 10
    if timeout 8 rostopic hz /cam2/rgb 2>/dev/null | grep -q "average rate"; then
      echo "Isaac ready"; break
    fi
  done

  # 2. Bridge
  ( cd /workspace/pre_work && nohup python3 -u /workspace/pre_work/nav_bridge/bridge_node.py \
      _rgb_topic:=/cam2/rgb _depth_topic:=/cam2/disp _camera_info_topic:=/cam2/camera_info \
      _output_topic:=/semantic_costmap/points \
      _checkpoint:=/workspace/pre_work/outputs/segmentation_baseline/best_model.pt \
      _navigation_config:=/workspace/pre_work/configs/navigation_label_map.json \
      _device:=cuda _usd_stage:="$ROOT/assets/$env.usd" \
      > /tmp/bridge.log 2>&1 & )

  # 3. Nav stack
  nohup roslaunch barakuda_bringup vln_bringup.launch rviz:=false \
    > /tmp/navstack.log 2>&1 &
  echo "Waiting for nav stack..."
  sleep 80

  # 4. Start frame recorder
  nohup python3 -u "$ROOT/scripts/record_video.py" /tmp/video_frames 3600 \
    > /tmp/recorder.log 2>&1 &
  echo "Frame recorder started"

  # 5. Send goal
  gx=${GX[$env]}; gy=${GY[$env]}
  echo "Sending goal ($gx, $gy)..."
  python3 -u -c "
import rospy, actionlib
from mbf_msgs.msg import MoveBaseAction, MoveBaseGoal
rospy.init_node('goal_client', anonymous=True)
ac = actionlib.SimpleActionClient('/move_base_flex/move_base', MoveBaseAction)
assert ac.wait_for_server(rospy.Duration(60)), 'no server'
g = MoveBaseGoal()
g.target_pose.header.frame_id = 'map'
g.target_pose.header.stamp = rospy.Time.now()
g.target_pose.pose.position.x = $gx
g.target_pose.pose.position.y = $gy
g.target_pose.pose.orientation.w = 1.0
ac.send_goal(g); print('GOAL_SENT', flush=True)
ac.wait_for_result(rospy.Duration(300))
print('RESULT', ac.get_state(), ac.get_result(), flush=True)
" 2>&1 | tee /tmp/nav_goal.log

  # 6. Stop recorder
  pkill -INT -f "[r]ecord_video.py"; sleep 2
  n_frames=$(ls /tmp/video_frames/*.png 2>/dev/null | wc -l)
  echo "Captured $n_frames frames"

  # 7. Assemble video with ffmpeg (on host)
  kill_stack

  if [ "$n_frames" -gt 10 ]; then
    echo "Assembling video..."
    ffmpeg -y -framerate 30 -i /tmp/video_frames/frame_%06d.png \
      -c:v libx264 -preset fast -crf 23 -vf "scale=640:480" \
      "$VIDEOS/nav_${env}.mp4" 2>&1 | tail -3
    echo "Saved $VIDEOS/nav_${env}.mp4"
  else
    echo "ERROR: not enough frames for $env"
  fi
  echo
done

echo "============================================"
echo "All videos saved to $VIDEOS/"
ls -la "$VIDEOS/"
