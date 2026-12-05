#https://docs.omniverse.nvidia.com/kit/docs/omni.graph/latest/omni.graph.core.Classes.html
#https://docs.omniverse.nvidia.com/kit/docs/omni.graph/latest/omni.graph.core/omni.graph.core.Graph.html
#https://docs.omniverse.nvidia.com/kit/docs/omni.graph/latest/omni.graph.core/omni.graph.core.Node.html
#https://docs.omniverse.nvidia.com/kit/docs/omni.graph/latest/omni.graph.core/omni.graph.core.Attribute.html#omni.graph.core.Attribute

from isaacsim import SimulationApp
import carb
import carb.settings
import time
import argparse
import rospy

# Parse --gui flag early (before SimulationApp init)
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument('--gui', action='store_true', default=False)
_pre_args, _ = _pre_parser.parse_known_args()

# Start the application
simulation_app = SimulationApp({
    "headless": not _pre_args.gui,
    "renderer": "RayTracedLighting"  # or "PathTracing"
})

import omni.kit.app
manager = omni.kit.app.get_app().get_extension_manager()
settings = carb.settings.get_settings()

# Set the node name BEFORE enabling the extension
settings.set("/exts/isaacsim.ros1.bridge/nodeName", "OmniIsaacRosBridgeLidar")
manager.set_extension_enabled_immediate("isaacsim.ros1.bridge", True)

# Core imports after SimulationApp is initialized
from isaacsim.core.utils.stage import open_stage
from isaacsim.core.utils.prims import get_prim_at_path
from isaacsim.core.api import World
import omni.timeline
import omni.usd
import omni.graph.core as og  # Use Omnigraph directly

import rospy
from nav_msgs.msg import Odometry

# Plotting imports
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving files
import matplotlib.pyplot as plt

from datetime import datetime
import threading
import os
import signal
import sys
import math
import numpy as np
from PIL import Image as PILImage
import omni.replicator.core as rep
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


# Global flag for shutdown
shutdown_requested = False

def signal_handler(signum, frame):
    """Handle Ctrl+C signal."""
    global shutdown_requested
    print("\n[Signal] Ctrl+C received, saving trajectory and shutting down...")
    shutdown_requested = True

# Register signal handler
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

def get_next_run_id(stage_name, output_dir):
    """Find the next available run ID by checking existing CSV files."""
    if not output_dir or not os.path.exists(output_dir):
        return 1
    
    existing_runs = []
    for f in os.listdir(output_dir):
        if f.startswith(stage_name + "_run") and f.endswith(".csv"):
            try:
                # Extract run number from filename like "stage_run001.csv"
                run_str = f.replace(stage_name + "_run", "").replace(".csv", "")
                existing_runs.append(int(run_str))
            except ValueError:
                pass
    
    if existing_runs:
        return max(existing_runs) + 1
    return 1


def load_all_runs(stage_name, output_dir):
    """Load all CSV files for a given stage."""
    runs = []
    
    if not output_dir or not os.path.exists(output_dir):
        return runs
    
    for f in sorted(os.listdir(output_dir)):
        if f.startswith(stage_name + "_run") and f.endswith(".csv"):
            filepath = os.path.join(output_dir, f)
            try:
                x, y = [], []
                with open(filepath, 'r') as file:
                    for line in file:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            parts = line.split(',')
                            if len(parts) == 2:
                                x.append(float(parts[0]))
                                y.append(float(parts[1]))
                
                if x and y:
                    # Extract run ID from filename
                    run_str = f.replace(stage_name + "_run", "").replace(".csv", "")
                    run_id = int(run_str)
                    runs.append({'x': x, 'y': y, 'run_id': run_id, 'filename': f})
            except Exception as e:
                print(f"[Loader] Error loading {f}: {e}")
    
    return runs


class TrajectoryRecorder:
    """Class to record and save 2D trajectory."""
    
    def __init__(self, topic_name="/imu/odometry", output_dir=".", stage_name=""):
        self.topic_name = topic_name
        self.output_dir = output_dir
        self.stage_name = stage_name
        
        # Get next run ID
        self.run_id = get_next_run_id(stage_name, output_dir)
        
        # File paths
        self.csv_path = os.path.join(output_dir, f"{stage_name}_run{self.run_id:03d}.csv")
        self.pdf_path = os.path.join(output_dir, f"{stage_name}.pdf")
        
        self.pos_x = []
        self.pos_y = []
        
        self.lock = threading.Lock()
        self.subscriber = None
        self.message_count = 0
        
    def odometry_callback(self, msg):
        """Callback for odometry messages."""
        with self.lock:
            self.pos_x.append(msg.pose.pose.position.x)
            self.pos_y.append(msg.pose.pose.position.y)
            self.message_count += 1
            
            # if self.message_count % 100 == 0:
            #     print(f"[Recorder] Received {self.message_count} odometry messages")
    
    def start_subscriber(self):
        """Start the ROS subscriber."""
        if not rospy.core.is_initialized():
            rospy.init_node('isaac_sim_trajectory', anonymous=True, disable_signals=True)
        
        self.subscriber = rospy.Subscriber(
            self.topic_name, 
            Odometry, 
            self.odometry_callback,
            queue_size=10
        )
        print(f"Subscribed to {self.topic_name}")
        print(f"This is Run {self.run_id}")
    
    def save_csv(self):
        """Save current trajectory to CSV file."""
        with self.lock:
            if len(self.pos_x) < 2:
                print(f"[Recorder] Not enough data points: {len(self.pos_x)}")
                return False
            x = list(self.pos_x)
            y = list(self.pos_y)
        
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            with open(self.csv_path, 'w') as f:
                f.write(f"# Run {self.run_id}\n")
                for xi, yi in zip(x, y):
                    f.write(f"{xi},{yi}\n")
            print(f"[Recorder] CSV saved: {self.csv_path}")
            return True
        except Exception as e:
            print(f"[Recorder] ERROR saving CSV: {e}")
            return False
    
    def save_pdf(self):
        """Generate PDF with all runs for this stage."""
        print(f"[Recorder] Generating PDF with all runs...")
        
        # Load all previous runs
        all_runs = load_all_runs(self.stage_name, self.output_dir)
        
        # Add current run
        # with self.lock:
        #     if len(self.pos_x) >= 2:
        #         all_runs.append({
        #             'x': list(self.pos_x),
        #             'y': list(self.pos_y),
        #             'run_id': self.run_id,
        #             'filename': f'{self.stage_name}_run{self.run_id:03d}.csv'
        #         })
        
        if not all_runs:
            print(f"[Recorder] No data to plot")
            return False
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Define colors for different runs
        colors = plt.cm.tab10.colors
        
        # Plot all runs
        for run in all_runs:
            color = colors[(run['run_id'] - 1) % len(colors)]
            ax.plot(run['x'], run['y'], '-', linewidth=1.5, color=color,
                   label=f'Run {run["run_id"]}', alpha=0.7)
        
        ax.set_title(f'2D Trajectory: {self.stage_name}\n{self.topic_name} ({len(all_runs)} runs)', fontsize=14)
        ax.set_xlabel('X (m)', fontsize=12)
        ax.set_ylabel('Y (m)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='datalim')
        #ax.legend(loc='upper left')
        
        plt.tight_layout()
        
        try:
            plt.savefig(self.pdf_path, format='pdf', dpi=150, bbox_inches='tight')
            print(f"[Recorder] PDF SAVED: {self.pdf_path}")
            print(f"[Recorder] Total runs in PDF: {len(all_runs)}")
        except Exception as e:
            print(f"[Recorder] ERROR saving PDF: {e}")
            return False
        finally:
            plt.close(fig)
        
        return True
    
    def stop(self):
        """Stop the recorder and save files."""
        print(f"[Recorder] Stopping...")
        if self.subscriber is not None:
            self.subscriber.unregister()
        self.save_csv()  # Save current run to CSV
        self.save_pdf()  # Generate PDF with all runs


class TopDownRecorder:
    """Records top-down map frames with a proxy marker tracking the robot.

    The robot mesh is hidden (it crashes RTX when rendered from high altitude)
    and replaced by a small emissive sphere whose position is updated each
    frame from the robot prim's world transform.
    """

    def __init__(self, stage, center, size, res, out_dir):
        self.stage = stage
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

        cx, cy = float(center[0]), float(center[1])
        fov = math.radians(12.0)
        z = size / (2.0 * math.tan(fov / 2.0))

        # --- top-down camera ---
        cam_path = "/World/_TopViewCam"
        UsdGeom.Camera.Define(stage, cam_path)
        cam = UsdGeom.Camera(stage.GetPrimAtPath(cam_path))
        cam.GetProjectionAttr().Set(UsdGeom.Tokens.perspective)
        cam.GetFocalLengthAttr().Set(100.0)
        cam.GetHorizontalApertureAttr().Set(20.955)
        cam.GetVerticalApertureAttr().Set(20.955)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 100000.0))
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(cam_path))
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, z))

        # --- hide robot mesh (prevents RTX segfault from high altitude) ---
        self.robot_prim_path = self._find_robot(stage)
        if self.robot_prim_path:
            prim = stage.GetPrimAtPath(self.robot_prim_path)
            UsdGeom.Imageable(prim).MakeInvisible()
            print(f"[TopDown] Hidden robot mesh at {self.robot_prim_path}")
        else:
            print("[TopDown] WARN: robot prim not found; proxy will stay at centre")

        # --- proxy marker (emissive red sphere) ---
        marker_path = "/World/_RobotProxy"
        UsdGeom.Sphere.Define(stage, marker_path)
        sphere = UsdGeom.Sphere(stage.GetPrimAtPath(marker_path))
        sphere.GetRadiusAttr().Set(1.5)
        mat_path = marker_path + "_Mat"
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, mat_path + "/PBR")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((1.0, 0.0, 0.0))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set((1.0, 0.0, 0.0))
        mat.CreateSurfaceOutput().ConnectToSource(
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        UsdShade.MaterialBindingAPI.Apply(
            stage.GetPrimAtPath(marker_path)).Bind(mat)
        marker_xf = UsdGeom.Xformable(stage.GetPrimAtPath(marker_path))
        marker_xf.ClearXformOpOrder()
        self.marker_translate = marker_xf.AddTranslateOp()
        self.marker_translate.Set(Gf.Vec3d(cx, cy, 1.0))

        # --- render product + annotator ---
        self.rp = rep.create.render_product(cam_path, (res, res))
        self.ann = rep.AnnotatorRegistry.get_annotator("rgb")
        self.ann.attach(self.rp)
        for _ in range(5):
            rep.orchestrator.step(rt_subframes=4)

        self.frame_count = 0
        print(f"[TopDown] cam=({cx},{cy},{z:.0f}) size={size} res={res} -> {out_dir}")

    @staticmethod
    def _find_robot(stage):
        for path in ("/map/barakuda/barakuda/barakuda/barakuda",
                     "/map/odom/odom/barakuda"):
            prim = stage.GetPrimAtPath(path)
            if prim and prim.IsValid():
                return path
        for prim in stage.Traverse():
            if prim.GetName() == "barakuda" and prim.IsA(UsdGeom.Xformable):
                return prim.GetPath().pathString
        return None

    def _robot_world_pos(self):
        if not self.robot_prim_path:
            return None, None
        prim = self.stage.GetPrimAtPath(self.robot_prim_path)
        if not prim or not prim.IsValid():
            return None, None
        xf = UsdGeom.Xformable(prim)
        wt = xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        t = wt.ExtractTranslation()
        return float(t[0]), float(t[1])

    def update(self):
        rx, ry = self._robot_world_pos()
        if rx is not None:
            self.marker_translate.Set(Gf.Vec3d(rx, ry, 1.0))
        rep.orchestrator.step(rt_subframes=1)
        data = self.ann.get_data()
        if data is not None and len(data) > 0:
            arr = np.asarray(data)
            rgb = arr[:, :, :3] if arr.ndim == 3 and arr.shape[2] >= 3 else arr
            PILImage.fromarray(rgb.astype(np.uint8)).save(
                os.path.join(self.out_dir, f"frame_{self.frame_count:06d}.png"))
            self.frame_count += 1
            if self.frame_count % 30 == 0:
                print(f"[TopDown] {self.frame_count} frames", flush=True)

    def close(self):
        try:
            self.ann.detach()
        except Exception:
            pass
        print(f"[TopDown] total frames: {self.frame_count}")


def access_sensor_graph(cam_name, cam_state, lidar):
    stage = omni.usd.get_context().get_stage()
    sensor_graph_path = "/map/odom/odom/barakuda/SensorGraph"
    graph = og.get_graph_by_path(sensor_graph_path)

    # If the sensor graph is not found (e.g. stage not fully loaded or path changed),
    # skip access instead of crashing so the sim can still run.
    if graph is None:
        print(f"[WARN] SensorGraph not found at {sensor_graph_path}, skipping sensor graph access")
        return

    # Mapping: topic prefix -> cam_name
    topic_to_cam = {
        "cam0/": "CameraLeft0",
        "cam1/": "CameraRight1",
        "cam2/": "CameraLeft2",
    }

    for node in graph.get_nodes():
        node_name = node.get_type_name()

        # Handle render product nodes
        if node_name == "isaacsim.core.nodes.IsaacCreateRenderProduct":
            cam_attr = node.get_attribute("inputs:cameraPrim")
            if cam_attr:
                camera_path = str(cam_attr.get())
                for i, name in enumerate(cam_name):
                    if name in camera_path:
                        enabled_attr = node.get_attribute("inputs:enabled")
                        if cam_state[i] == 0:
                            print(f"Disabling RenderProduct for {name}")
                            node.set_disabled(True)
                            if enabled_attr:
                                enabled_attr.set(False)
                        else:
                            print(f"Enabling RenderProduct for {name}")
                            node.set_disabled(False)
                            if enabled_attr:
                                enabled_attr.set(True)
                        break

        # Handle camera helper nodes
        if node_name == "isaacsim.ros1.bridge.ROS1CameraHelper":
            topic_attr = node.get_attribute("inputs:topicName")
            if topic_attr:
                topic = str(topic_attr.get())
                for prefix, cam in topic_to_cam.items():
                    if topic.startswith(prefix):
                        cam_idx = cam_name.index(cam) if cam in cam_name else -1
                        enabled_attr = node.get_attribute("inputs:enabled")
                        # Always disable depth_pcl topics
                        if "depth_pcl" in topic:
                            print(f"Disabling ROS1CameraHelper (depth_pcl): {topic}")
                            node.set_disabled(True)
                            if enabled_attr:
                                enabled_attr.set(False)
                        elif cam_idx >= 0 and cam_state[cam_idx] == 0:
                            print(f"Disabling ROS1CameraHelper: {topic}")
                            node.set_disabled(True)
                            if enabled_attr:
                                enabled_attr.set(False)
                        else:
                            print(f"Enabling ROS1CameraHelper: {topic}")
                            node.set_disabled(False)
                            if enabled_attr:
                                enabled_attr.set(True)
                        break

        # Handle lidar
        if node_name == "isaacsim.ros1.bridge.ROS1RtxLidarHelper" and lidar == 0:
            node.set_disabled(True)
            enabled_attr = node.get_attribute("inputs:enabled")
            if enabled_attr:
                enabled_attr.set(False)
            print("Disabling Lidar")

def run(path_stage, odom_topic="/imu/odometry", output_dir='/lvhome/run-stack-nav',
        sensor='lidar', record=False,
        topdown_dir=None, topdown_center=None, topdown_size=80.0, topdown_res=1024):
    global shutdown_requested

    # Resolve to absolute path relative to the current working directory
    if not path_stage.startswith('/'):
        path_stage = os.path.abspath(path_stage)

    # Load your USD
    open_stage(path_stage)

    # Create a World instance to manage the simulation
    world = World()
    stage = omni.usd.get_context().get_stage()

    # robot_prim_path = "/map/barakuda/barakuda/barakuda/barakuda"
    # robot_prim = get_prim_at_path(robot_prim_path)
    
    # Get the timeline interface and start simulation
    timeline = omni.timeline.get_timeline_interface()

    # 1 = sensor activated, 0 = sensor disabled
    if sensor == 'lidar' or sensor == 'mono':
        cam_name = ["CameraLeft0", "CameraLeft2", "CameraRight1"]
        cam_state = [0, 1, 0] # Left = "CameraLeft0", Middle = "CameraLeft2", Right = "CameraRight1"
        lidar = 1
    else:
        cam_name = ["CameraLeft0", "CameraLeft2", "CameraRight1"]
        cam_state = [1, 0, 1] # Left = "CameraLeft0", Middle = "CameraLeft2", Right = "CameraRight1"
        lidar = 1
        print(f"[DEBUG] Stereo mode: cam_state={cam_state}")
    # access_sensor_graph(cam_name, cam_state, lidar)  # Check sensor graph before starting simulation

    #rospy.init_node('isaac_sim_lidar', anonymous=True)

    # Generate unique output path
    recorder = None
    if record:
        base_stage_name = os.path.splitext(os.path.basename(path_stage))[0]
        stage_name = f"{sensor}_{base_stage_name}"

        # Initialize trajectory recorder
        recorder = TrajectoryRecorder(
            topic_name=odom_topic, 
            output_dir=output_dir,
            stage_name=stage_name
        )
        recorder.start_subscriber()
        print(f"Recording trajectory from: {odom_topic}")
        print(f"CSV will be saved to: {recorder.csv_path}")
        print(f"PDF will be saved to: {recorder.pdf_path}")
        print(f"Press Ctrl+C to stop and save the trajectory.")
    else:
        print("Trajectory recording disabled")

    timeline.play()
    # Let the simulation initialize
    for _ in range(10):
        world.step(render=True)

    access_sensor_graph(cam_name, cam_state, lidar)

    # --- top-down recorder ---
    topdown = None
    if topdown_dir:
        if topdown_center is None:
            topdown_center = (0.0, 0.0)
        topdown = TopDownRecorder(stage, topdown_center, topdown_size,
                                  topdown_res, topdown_dir)

    # Main loop - check for shutdown flag
    step_count = 0
    while simulation_app.is_running() and not shutdown_requested:
        world.step(render=True)
        time.sleep(0.033)
        step_count += 1
        if topdown and step_count % 15 == 0:  # low-freq top-down (minimise render overhead)
            topdown.update()

    # Cleanup
    if topdown is not None:
        topdown.close()
    if recorder is not None:
        print("[Main] Exiting main loop, saving data...")
        recorder.stop()
    simulation_app.close()
    print("[Main] Done.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Isaac Sim with trajectory recording to PDF')
    parser.add_argument('--stage', '-s', required=True, help='Environment stage to load')
    parser.add_argument('--odom-topic', '-o', default='/imu/odometry', help='Odometry topic (default: /imu/odometry)')
    parser.add_argument('--output-dir', '-d', default='/lvhome/run-stack-nav', help='Output directory for PDF (default: current directory)')
    parser.add_argument('--sensor', type=str, choices=['lidar', 'mono', 'stereo'], help='Sensor type: lidar, mono, or stereo')
    parser.add_argument('--record', action='store_true', help='Enable trajectory recording')
    parser.add_argument('--gui', action='store_true', help='Run with Isaac Sim GUI (default: headless)')
    parser.add_argument('--topdown-dir', default=None, help='If set, record top-down map frames to this directory')
    parser.add_argument('--topdown-center', default=None, help='Top-down camera centre cx,cy in world metres')
    parser.add_argument('--topdown-size', type=float, default=80.0, help='Top-down footprint size in metres')
    parser.add_argument('--topdown-res', type=int, default=1024, help='Top-down image resolution')
    args = parser.parse_args()

    td_center = None
    if args.topdown_center:
        td_center = [float(v) for v in args.topdown_center.split(",")]

    run(args.stage, odom_topic=args.odom_topic, output_dir=args.output_dir,
        sensor=args.sensor, record=args.record,
        topdown_dir=args.topdown_dir, topdown_center=td_center,
        topdown_size=args.topdown_size, topdown_res=args.topdown_res)