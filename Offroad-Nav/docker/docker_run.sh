SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
PRE_WORK_DIR="$(dirname "$REPO_DIR")/pre_work"

docker run --name nav_stack_container -dit --gpus all -e "ACCEPT_EULA=Y" --rm --network=host --detach-keys="ctrl-n" \
    -e "PRIVACY_CONSENT=Y" \
    --env="DISPLAY=:0" \
    --volume="/run/user/1000/gdm/Xauthority:/root/.Xauthority:rw" \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw \
    -v ~/docker/isaac-sim/cache/ov:/root/.cache/ov:rw \
    -v ~/docker/isaac-sim/cache/pip:/root/.cache/pip:rw \
    -v ~/docker/isaac-sim/cache/glcache:/root/.cache/nvidia/GLCache:rw \
    -v ~/docker/isaac-sim/cache/computecache:/root/.nv/ComputeCache:rw \
    -v ~/docker/isaac-sim/logs:/root/.nvidia-omniverse/logs:rw \
    -v ~/docker/isaac-sim/data:/root/.local/share/ov/data:rw \
    -v ~/docker/isaac-sim/documents:/root/Documents:rw \
    -v "${REPO_DIR}:/workspace/Offroad-Nav" \
    -v "${PRE_WORK_DIR}:/workspace/pre_work" \
    nav_stack:vln-x11


