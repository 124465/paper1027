#!/usr/bin/env bash
# Resumable batch navigation runs -> per-run trajectory CSVs for the Fig.4 figure.
#
# For every (environment, goal distance, repetition) it brings up a fresh
# Isaac Sim + nav_bridge + nav stack, sends the goal, records the trajectory via
# run_isaacenv.py --record, then stops Isaac (which flushes the CSV).
#
# Organised as nav_runs/<env>_g<dist>/mono_<env>_runNNN.csv so plot_fig4.py can
# discover them. Already-finished runs are skipped, so the script can be safely
# re-launched after an interruption.
#
# Progress: tail -f /tmp/batch.log
# Overrides: ENVS="easy" GOALS="10 20" N=3 ./scripts/batch_runs.sh

ROOT=/workspace/Offroad-Nav
RUNS="$ROOT/nav_runs"
BATCHLOG=/tmp/batch.log
SENSOR="${SENSOR:-mono}"

ENVS_STR="${ENVS:-easy medium hard}"
GOALS_STR="${GOALS:-10 20 30}"
N="${N:-10}"
DRIVE_TIMEOUT="${DRIVE_TIMEOUT:-150}"   # sim-seconds to wait for each navigation
WALL_BUDGET="${WALL_BUDGET:-1800}"      # wall-seconds to wait for the client per run

log(){ echo "[$(date +'%m-%d %H:%M:%S')] $*" | tee -a "$BATCHLOG"; }

goal_xy(){
  case "$1" in
    10) echo "10.735741716354974 -6.221199084140879" ;;
    20) echo "20.480000 13.220000" ;;
    30) echo "30.950000 -13.470000" ;;
  esac
}

kill_stack(){
  pkill -INT -f "[r]un_isaacenv.py" 2>/dev/null
  sleep 2
  for p in "[r]un_isaacenv.py" "[b]ridge_node.py" "[g]oal_client" \
           "[r]oslaunch" "[s]tatic_transform_publisher" "[e]levation_mapping_node" \
           "[m]bf_gridmap_nav" "[r]obot_state_publisher" "[g]rid_map" "[t]f2_ros" \
           "[n]odelet" "[r]viz"; do
    pkill -9 -f "$p" 2>/dev/null
  done
  sleep 4
}

source /opt/ros/noetic/setup.bash
source "$ROOT/nav_stack/devel/setup.bash"

# roscore must be up
if ! pgrep -f "[r]oscore" >/dev/null 2>&1; then
  log "starting roscore"
  nohup roscore > /tmp/roscore.log 2>&1 &
  sleep 8
fi
rosparam set /use_sim_time true 2>/dev/null

log "BATCH START envs='$ENVS_STR' goals='$GOALS_STR' N=$N"

for env in $ENVS_STR; do
  for goal in $GOALS_STR; do
    outdir="$RUNS/${env}_g${goal}"
    mkdir -p "$outdir"
    read -r gx gy <<< "$(goal_xy "$goal")"
    for i in $(seq 1 "$N"); do
      have=$(ls "$outdir"/*_run*.csv 2>/dev/null | wc -l)
      if [ "$have" -ge "$i" ]; then
        log "skip $env g$goal run$i (already have $have)"
        continue
      fi
      log "=== START $env goal=${goal}m run=$i -> $outdir ==="

      kill_stack

      cd "$ROOT"
      env -u DISPLAY PYTHONUNBUFFERED=1 nohup ./isaac/python.sh scripts/run_isaacenv.py \
        --stage "assets/$env.usd" --sensor "$SENSOR" --record --output-dir "$outdir" \
        > /tmp/isaac.log 2>&1 &

      ok=0
      for w in $(seq 1 24); do
        sleep 10
        if timeout 8 rostopic hz /cam2/rgb 2>/dev/null | grep -q "average rate"; then ok=1; break; fi
      done
      if [ "$ok" != 1 ]; then
        log "WARN: Isaac/cam2 not ready for $env g$goal run$i; aborting this run"
        kill_stack
        continue
      fi

      ( cd /workspace/pre_work && nohup python3 -u /workspace/pre_work/nav_bridge/bridge_node.py \
          _rgb_topic:=/cam2/rgb _depth_topic:=/cam2/disp _camera_info_topic:=/cam2/camera_info \
          _output_topic:=/semantic_costmap/points \
          _checkpoint:=/workspace/pre_work/outputs/segmentation_baseline/best_model.pt \
          _navigation_config:=/workspace/pre_work/configs/navigation_label_map.json \
          _device:=cuda _usd_stage:="$ROOT/assets/$env.usd" \
          > /tmp/bridge.log 2>&1 & )

      nohup roslaunch barakuda_bringup vln_bringup.launch rviz:=false \
        > /tmp/navstack.log 2>&1 &

      sleep 80

      nohup python3 -u -c "
import rospy, actionlib
from mbf_msgs.msg import MoveBaseAction, MoveBaseGoal
rospy.init_node('goal_client', anonymous=True)
ac = actionlib.SimpleActionClient('/move_base_flex/move_base', MoveBaseAction)
if not ac.wait_for_server(rospy.Duration(90)):
    print('NO_SERVER'); raise SystemExit(1)
g = MoveBaseGoal()
g.target_pose.header.frame_id = 'map'
g.target_pose.header.stamp = rospy.Time.now()
g.target_pose.pose.position.x = $gx
g.target_pose.pose.position.y = $gy
g.target_pose.pose.orientation.w = 1.0
ac.send_goal(g); print('GOAL_SENT', flush=True)
ac.wait_for_result(rospy.Duration($DRIVE_TIMEOUT))
print('RESULT', ac.get_state(), ac.get_result(), flush=True)
" > /tmp/nav_goal.log 2>&1 &

      res=""
      for w in $(seq 1 $((WALL_BUDGET / 5))); do
        sleep 5
        if grep -qE "^(RESULT|NO_SERVER)" /tmp/nav_goal.log 2>/dev/null; then
          res=$(grep -m1 -E "^(RESULT|NO_SERVER)" /tmp/nav_goal.log)
          break
        fi
      done
      log "$env g$goal run$i -> ${res:-TIMEOUT}"

      pkill -INT -f "[r]un_isaacenv.py" 2>/dev/null
      sleep 12
      kill_stack
      nfiles=$(ls "$outdir"/*_run*.csv 2>/dev/null | wc -l)
      log "$env g$goal: CSV count now $nfiles"
    done
  done
done

log "BATCH COMPLETE"
