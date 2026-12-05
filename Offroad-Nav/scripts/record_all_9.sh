#!/usr/bin/env bash
# Record 3 environments x 3 goal distances = 9 dual-view videos, using our own
# navigation stack. Each (env,dist) job is retried up to MAX_ATTEMPTS times
# until the robot REACHES the goal (navigation is stochastic).
#
# Outputs: figs/videos/nav_<env>_g<dist>.mp4   (e.g. nav_easy_g10.mp4)
#
# Designed to survive an SSH disconnect -- launch it DETACHED, e.g.:
#   sudo -n docker exec -d nav_stack_container bash -c \
#     "cd /workspace/Offroad-Nav && nohup bash scripts/record_all_9.sh \
#        > /workspace/Offroad-Nav/record_all9.log 2>&1"
# The log then appears on the host at Offroad-Nav/record_all9.log.
# Overridable via env vars: ENVS, DISTS, MAX_ATTEMPTS.
set +e

ROOT=/workspace/Offroad-Nav
cd "$ROOT" || exit 1

ENVS="${ENVS:-easy medium hard}"
DISTS="${DISTS:-10 20 30}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"

echo "######## record_all_9 START $(date) ########"
echo "ENVS=$ENVS  DISTS=$DISTS  MAX_ATTEMPTS=$MAX_ATTEMPTS"

for env in $ENVS; do
  for dist in $DISTS; do
    out="$ROOT/figs/videos/nav_${env}_g${dist}.mp4"
    echo "######## JOB env=$env dist=${dist}m -> $(basename "$out")  $(date) ########"
    ok=0
    for att in $(seq 1 "$MAX_ATTEMPTS"); do
      echo "---- attempt $att/$MAX_ATTEMPTS : $env goal=${dist}m  $(date) ----"
      bash "$ROOT/scripts/record_dual_video.sh" "${env}:${dist}"
      rc=$?
      if [ "$rc" -eq 0 ] && [ -f "$out" ]; then
        echo "---- OK $env goal=${dist}m (attempt $att)  $(date) ----"
        ok=1; break
      fi
      echo "---- FAILED $env goal=${dist}m (attempt $att, rc=$rc)  $(date) ----"
    done
    [ "$ok" -eq 1 ] || echo "!!!! GAVE UP $env goal=${dist}m after $MAX_ATTEMPTS attempts"
  done
done

echo "######## record_all_9 DONE $(date) ########"
echo "######## summary ########"
for env in $ENVS; do
  for dist in $DISTS; do
    f="$ROOT/figs/videos/nav_${env}_g${dist}.mp4"
    if [ -f "$f" ]; then echo "  OK      nav_${env}_g${dist}.mp4"; else echo "  MISSING nav_${env}_g${dist}.mp4"; fi
  done
done
