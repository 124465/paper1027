# Scripts

Utility and launch scripts for the off-road navigation stack.

## Files

### `launch_nav.sh`

**Main launch script** — starts the full navigation pipeline (roscore, Isaac Sim, elevation mapping, move_base) in a single command.

```bash
# Headless mode (no GUI)
./scripts/launch_nav.sh --stage assets/easy.usd --headless --sensor lidar

# GUI mode (with Isaac Sim viewport)
./scripts/launch_nav.sh --stage assets/easy.usd --sensor lidar

# With RViz and a nav goal
./scripts/launch_nav.sh --stage assets/medium.usd --sensor mono --rviz \
    --goal '{header: {frame_id: "odom"}, pose: {position: {x: 10, y: 0, z: 0}, orientation: {w: 1}}}'
```

| Option | Default | Description |
|--------|---------|-------------|
| `--stage, -s` | *(required)* | Path to USD stage file |
| `--headless` | off (GUI) | Run Isaac Sim without a viewport |
| `--sensor` | `lidar` | Sensor mode: `lidar`, `mono`, or `stereo` |
| `--rviz` | off | Launch RViz |
| `--port` | `11311` | ROS master port |
| `--goal` | *(none)* | Navigation goal (PoseStamped YAML) |
| `--timeout` | `0` (unlimited) | Auto-stop after N minutes |

Press **Ctrl+C** to gracefully shut down all processes.

### `run_isaacenv.py`

Python script that runs Isaac Sim, loads a USD stage, starts the simulation, and manages the sensor graph (enabling/disabling cameras and lidar based on the chosen sensor mode).

```bash
# Headless
./isaac/python.sh scripts/run_isaacenv.py --stage assets/easy.usd --sensor lidar

# With GUI
./isaac/python.sh scripts/run_isaacenv.py --stage assets/easy.usd --sensor lidar --gui

# With trajectory recording
./isaac/python.sh scripts/run_isaacenv.py --stage assets/easy.usd --sensor lidar --record --output-dir ./results
```

| Option | Default | Description |
|--------|---------|-------------|
| `--stage, -s` | *(required)* | USD stage file path |
| `--sensor` | *(required)* | `lidar`, `mono`, or `stereo` |
| `--gui` | off | Run with Isaac Sim GUI instead of headless |
| `--odom-topic, -o` | `/imu/odometry` | Odometry topic for recording |
| `--output-dir, -d` | `/lvhome/run-stack-nav` | Output directory for trajectory CSV/PDF |
| `--record` | off | Enable trajectory recording |

### `install_isaac.sh`

Post-installation setup script. Run this after extracting Isaac Sim into `isaac/`:

1. Links the `terrain.generator` extension into `isaac/extsUser/`
2. Installs the `perlin_noise` Python dependency for terrain generation
3. Generates the dome lidar configuration (`osdome_singleshot_datasheet_spec.json`)

```bash
./scripts/install_isaac.sh
```

### `generate_dome_lidar.py`

Generates a custom Ouster OS0 dome lidar configuration file and places it in the Isaac Sim lidar configs directory. Called automatically by `install_isaac.sh`.

---

## Evaluation / figure scripts

### `capture_topview.py`

Renders an orthographic-like top-down view of a stage and writes a pixel↔world
mapping (`<name>_meta.json`) self-calibrated with magenta markers.

```bash
./isaac/python.sh scripts/capture_topview.py \
  --stage assets/easy.usd --outdir topviews_fig4 --name easy \
  --center 11.9,22.1 --size 78 --res 2048
```

| Option | Default | Description |
|--------|---------|-------------|
| `--center` | `15,0` | Framing centre in world metres (`cx,cy`) |
| `--size` | `60` | Square footprint in metres |
| `--res` | `2048` | Output image resolution |
| `--fovdeg` | `12` | FOV; altitude is derived as `size/(2·tan(fov/2))` |
| `--hide` | — | Prim paths to hide before rendering (e.g. robot) |

Outputs `<name>_calib.png` (with markers), `<name>_bg.png` (clean), `<name>_meta.json`.

### `batch_runs.sh`

Resumable batch collector: for every (env, goal, repetition) it brings up Isaac +
bridge + nav stack, sends the goal, records the trajectory, and saves it to
`nav_runs/<env>_g<dist>/`. Already-finished runs are skipped. Progress: `/tmp/batch.log`.

```bash
ENVS="easy medium hard" GOALS="10 20 30" N=10 ./scripts/batch_runs.sh
```

### `eval_metrics.py`

Computes SR / SPL / DR (paper definitions, success ≤ 2 m) from the recorded CSVs.

```bash
python3 scripts/eval_metrics.py --runs-root nav_runs --out figs/metrics.json
```

### `plot_fig4.py`

Renders the Fig.4-style figure: basemap + overlaid trajectories (map→world
transform is built in).

```bash
python3 scripts/plot_fig4.py --topview-dir topviews_fig4 --runs-root nav_runs --out figs/fig4_final.png
```

### `record_video.py` / `record_videos.sh`

`record_video.py` subscribes to `/cam2/rgb` and dumps frames to PNG;
`record_videos.sh` orchestrates one successful run per environment and the
`ffmpeg` assembly into `figs/videos/nav_<env>.mp4`.

