#!/usr/bin/env bash
# Record dual-view navigation videos:
#   left  = robot first-person camera (/cam2/rgb)
#   right = top-down map view showing the robot moving over the whole map
#
# The top-down view is NOT rendered inside Isaac Sim (that slowed the sim ~3.5x
# and prevented the runs from completing). Instead this script records the robot
# pose alongside every camera frame and afterwards draws the robot marker +
# trail on the static top-view basemap (make_topdown_frames.py).
#
# Usage: bash scripts/record_dual_video.sh [env:dist ...]
#   env  in {easy, medium, hard}
#   dist in {10, 20, 30}   (goal point, see GOAL_X / GOAL_Y below)
#   default (no args): easy:10 medium:20 hard:30
#   e.g.  bash scripts/record_dual_video.sh hard:30
#
# A video is only written when the robot REACHES its goal (so a failed attempt
# never overwrites a good one).
# Exit code: 0 if every requested job reached its goal, 1 otherwise.
set +e

ROOT=/workspace/Offroad-Nav
VIDEOS="$ROOT/figs/videos"
mkdir -p "$VIDEOS"

source /opt/ros/noetic/setup.bash
source "$ROOT/nav_stack/devel/setup.bash" 2>/dev/null

# Goal points in the map frame, keyed by nominal distance.
declare -A GOAL_X GOAL_Y
GOAL_X[10]=10.735741716354974; GOAL_Y[10]=-6.221199084140879
GOAL_X[20]=20.48;              GOAL_Y[20]=13.22
GOAL_X[30]=30.95;              GOAL_Y[30]=-13.47

JOBS="${*:-easy:10 medium:20 hard:30}"

kill_all(){
  pkill -INT -f "[r]un_isaacenv.py" 2>/dev/null; sleep 2
  for p in "[r]un_isaacenv.py" "[b]ridge_node.py" "[r]oslaunch" "[s]tatic_transform_publisher" \
           "[e]levation_mapping_node" "[m]bf_gridmap_nav" "[g]oal_client" "[r]ecord_video.py" \
           "[r]oscore" "[r]osmaster" "[r]osout"; do
    pkill -9 -f "$p" 2>/dev/null
  done
  sleep 3
}

ALL_OK=1

for job in $JOBS; do
  env="${job%%:*}"
  dist="${job##*:}"
  gx="${GOAL_X[$dist]}"
  gy="${GOAL_Y[$dist]}"
  out="$VIDEOS/nav_${env}_g${dist}.mp4"

  echo "============================================"
  echo "=== Recording $env  goal=${dist}m  -> $(basename "$out") ==="
  echo "============================================"

  if [ -z "$gx" ] || [ -z "$gy" ]; then
    echo "ERROR: unknown goal distance '$dist' (job '$job'); skip"
    ALL_OK=0
    continue
  fi

  kill_all
  rm -rf /tmp/video_frames /tmp/topdown_frames
  mkdir -p /tmp/video_frames /tmp/topdown_frames

  roscore > /tmp/roscore.log 2>&1 &
  sleep 3
  echo "roscore started"

  # 1. Isaac (no extra top-down render product)
  cd "$ROOT"
  PYTHONUNBUFFERED=1 nohup ./isaac/python.sh scripts/run_isaacenv.py \
    --stage "assets/$env.usd" --sensor mono \
    > /tmp/isaac.log 2>&1 &
  ISAAC_PID=$!
  echo "Isaac starting (PID=$ISAAC_PID)..."

  READY=0
  for w in $(seq 1 30); do
    sleep 10
    if ! kill -0 $ISAAC_PID 2>/dev/null; then
      echo "ERROR: Isaac process died"; tail -30 /tmp/isaac.log; break
    fi
    if timeout 8 rostopic hz /cam2/rgb 2>/dev/null | grep -q "average rate"; then
      echo "Isaac ready (wait ${w}0s)"; READY=1; break
    fi
    echo "  waiting... (${w}0s)"
  done
  if [ "$READY" -ne 1 ]; then
    echo "ERROR: Isaac not ready for $env, skipping"; kill_all; ALL_OK=0; continue
  fi

  # 2. Bridge
  cd /workspace/pre_work
  nohup python3 -u nav_bridge/bridge_node.py \
    _rgb_topic:=/cam2/rgb _depth_topic:=/cam2/disp _camera_info_topic:=/cam2/camera_info \
    _output_topic:=/semantic_costmap/points \
    _checkpoint:=/workspace/pre_work/outputs/segmentation_baseline/best_model.pt \
    _navigation_config:=/workspace/pre_work/configs/navigation_label_map.json \
    _device:=cuda _usd_stage:="$ROOT/assets/$env.usd" \
    > /tmp/bridge.log 2>&1 &
  echo "Bridge starting..."

  # 3. Nav stack
  nohup roslaunch barakuda_bringup vln_bringup.launch rviz:=false \
    > /tmp/navstack.log 2>&1 &
  echo "Nav stack starting..."
  sleep 80

  # 4. Camera + pose recorder
  nohup python3 -u "$ROOT/scripts/record_video.py" \
    /tmp/video_frames 12000 /tmp/video_frames/poses.csv \
    > /tmp/recorder.log 2>&1 &
  echo "Camera+pose recorder started"

  # 5. Send goal, poll odometry until within threshold
  goal_out="/tmp/goal_${env}_g${dist}.out"
  echo "Sending goal ($gx, $gy)..."
  python3 -u -c "
import math, time
import rospy, actionlib
from mbf_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import Odometry
rospy.init_node('goal_client', anonymous=True)
ac = actionlib.SimpleActionClient('/move_base_flex/move_base', MoveBaseAction)
if not ac.wait_for_server(rospy.Duration(60)):
    print('ERROR: no action server'); raise SystemExit(2)
gx, gy = $gx, $gy
g = MoveBaseGoal()
g.target_pose.header.frame_id = 'map'
g.target_pose.header.stamp = rospy.Time.now()
g.target_pose.pose.position.x = gx
g.target_pose.pose.position.y = gy
g.target_pose.pose.orientation.w = 1.0
ac.send_goal(g); print('GOAL_SENT', flush=True)
pos = {'x': None, 'y': None}
def cb(msg):
    pos['x'] = msg.pose.pose.position.x; pos['y'] = msg.pose.pose.position.y
rospy.Subscriber('/imu/odometry', Odometry, cb, queue_size=1)
t0 = time.time(); WALL_MAX = 5400; STUCK_SECS = 1800
best = None; last_improve = t0
while not rospy.is_shutdown():
    st = ac.get_state()
    if st in (3,4,5,6,7,8,9):
        print('RESULT_STATE', st, flush=True); break
    if pos['x'] is not None:
        d = math.hypot(pos['x']-gx, pos['y']-gy)
        if d <= 2.0:
            print('REACHED dist=%.2f' % d, flush=True); ac.cancel_goal(); break
        if best is None or d < best - 0.5:
            best = d; last_improve = time.time()
    if time.time() - last_improve > STUCK_SECS:
        print('STUCK best=%.2f' % (best if best is not None else -1.0), flush=True); ac.cancel_goal(); break
    if time.time() - t0 > WALL_MAX:
        print('TIMEOUT wall-clock', flush=True); ac.cancel_goal(); break
    time.sleep(1.0)
" 2>&1 | tee "$goal_out"

  # 6. Stop recording
  pkill -INT -f "[r]ecord_video.py"; sleep 2
  kill -INT $ISAAC_PID 2>/dev/null; sleep 5

  n_cam=$(ls /tmp/video_frames/*.png 2>/dev/null | wc -l)
  echo "Captured camera frames: $n_cam"
  kill_all

  reached=0
  grep -q "REACHED" "$goal_out" 2>/dev/null && reached=1

  if [ "$reached" -ne 1 ] || [ "$n_cam" -lt 10 ]; then
    echo "SKIP ${env} goal=${dist}m (reached=$reached, frames=$n_cam) -- no video written"
    ALL_OK=0
    continue
  fi

  # 7. Generate top-down frames from recorded poses
  python3 "$ROOT/scripts/make_topdown_frames.py" \
    --env "$env" --topview-dir "$ROOT/topviews_fig4" \
    --poses /tmp/video_frames/poses.csv --out /tmp/topdown_frames
  n_top=$(ls /tmp/topdown_frames/*.png 2>/dev/null | wc -l)

  # 8. Assemble (derive fps so both streams share the same duration and the
  # resulting clip is roughly TARGET_DUR seconds long)
  echo "Assembling dual-view video..."
  TARGET_DUR=150
  CAM_FPS=$(python3 -c "print(max(6, round($n_cam/$TARGET_DUR)))")
  TOP_FPS=$(python3 -c "print(max(1, round($CAM_FPS*$n_top/max(1,$n_cam))))")
  echo "  cam=$n_cam @ ${CAM_FPS}fps ; top=$n_top @ ${TOP_FPS}fps"

  # NOTE: -pix_fmt yuv420p is required. PNG input is RGB and libx264 would
  # otherwise pick the High 4:4:4 profile, which most players cannot open.
  ffmpeg -y -framerate $CAM_FPS -i /tmp/video_frames/frame_%06d.png \
    -c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p -vf "scale=640:480" \
    /tmp/cam_${env}.mp4 2>&1 | tail -1
  ffmpeg -y -framerate $TOP_FPS -i /tmp/topdown_frames/frame_%06d.png \
    -c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p -vf "scale=480:480" \
    /tmp/top_${env}.mp4 2>&1 | tail -1
  ffmpeg -y -i /tmp/cam_${env}.mp4 -i /tmp/top_${env}.mp4 \
    -filter_complex "[0:v]setpts=PTS-STARTPTS[l];[1:v]setpts=PTS-STARTPTS[r];[l][r]hstack" \
    -c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p -movflags +faststart \
    "$out" 2>&1 | tail -1

  echo "Saved: $out"
  rm -f /tmp/cam_${env}.mp4 /tmp/top_${env}.mp4
  echo
done

if [ "$ALL_OK" -eq 1 ]; then exit 0; else exit 1; fi
