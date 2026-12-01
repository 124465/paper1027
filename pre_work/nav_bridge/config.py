"""Runtime configuration for the bridge.

All values that a user would reasonably want to change between an Isaac ``easy``
and ``hard`` run live here so they can be overridden from ROS parameters
(``~param``) without editing code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BridgeConfig:
    # --- Topics -------------------------------------------------------------
    rgb_topic: str = "/cam2/rgb"
    camera_info_topic: str = "/cam2/camera_info"
    depth_topic: str = "/cam2/depth"
    output_topic: str = "/semantic_costmap/points"
    output_frame_id: str = ""

    # --- Model --------------------------------------------------------------
    checkpoint: str = "outputs/segmentation_baseline/best_model.pt"
    model_device: str = "cuda"
    seg_image_size: int = 512

    # --- Geometry -----------------------------------------------------------
    # Subsampling of the depth map before back-projection. 2 keeps a 550x688
    # frame at ~94k points, which is what the elevation mapper and a 4 GB card
    # can absorb at 10 Hz.
    stride: int = 2
    min_depth: float = 0.1
    max_depth: float = 20.0
    # Drop points more than this far above the optical axis (sky / canopy).
    # None disables. Offroad-Nav's own mono profile only keeps points up to
    # max_depth_pcl = 20 m and relies on the mapper's height filter instead.
    drop_ceiling: Optional[float] = 2.0

    # --- Intrinsics ---------------------------------------------------------
    # Resolution order:
    #   1. /cam2/camera_info if Isaac publishes it
    #   2. the USD stage (focalLength + apertures) -- exact, and Isaac does NOT
    #      publish camera_info for this SensorGraph, so this is the real path
    #   3. fallback_hfov_deg, a guess that emits a loud warning
    usd_stage: str = ""
    usd_camera_prim: str = "CameraLeft2"
    fallback_hfov_deg: float = 90.0

    # --- Pacing -------------------------------------------------------------
    # Publish rate cap. The depth topic drives the loop, so this only throttles.
    max_rate_hz: float = 10.0
    # Reject frames whose point cloud is implausible instead of publishing them.
    min_points: int = 100

    # --- Cost --------------------------------------------------------------
    obstacle_threshold: int = 250
    navigation_config: str = "configs/navigation_label_map.json"


@dataclass
class ReactiveConfig:
    """Parameters for the self-driving node (:mod:`nav_bridge.reactive_driver_node`).

    That node runs pre_work's *own* planner (pixel-space A* + decision policy)
    and drives the robot itself, so it needs no depth and no camera intrinsics --
    just the RGB stream.
    """

    # --- IO -----------------------------------------------------------------
    rgb_topic: str = "/cam2/rgb"
    cmd_vel_topic: str = "/cmd_vel"

    # --- Model --------------------------------------------------------------
    checkpoint: str = "outputs/segmentation_baseline/best_model.pt"
    navigation_config: str = "configs/navigation_label_map.json"
    model_device: str = "cuda"
    seg_image_size: int = 512

    # --- Planning -----------------------------------------------------------
    obstacle_threshold: int = 250
    # Cap the segmentation + A* rate; the RGB stream may run much faster.
    max_rate_hz: float = 10.0
    # A* runs on the cost map downsampled by this factor (block-max, so
    # obstacles are preserved).  Pixel-space A* is pure Python: at 512x512 one
    # plan takes ~5 s, far too slow for closed-loop control, while 128x128
    # (factor 4) plans in tens of milliseconds with no loss of steering quality.
    plan_downsample: int = 4

    # --- Control ------------------------------------------------------------
    # cmd_vel publish rate (also drives the stale-frame watchdog).
    publish_rate_hz: float = 20.0
    forward_speed: float = 0.5      # m/s at zero heading error
    max_angular: float = 0.8        # rad/s clamp
    heading_gain: float = 2.0       # rad/s per rad of heading error
    # Publish zero velocity if no fresh plan arrived within this many seconds.
    stop_on_stale_sec: float = 1.0

    # --- Goal input ---------------------------------------------------------
    # Optional waypoint (geometry_msgs/PoseStamped) in ``goal_frame``.  When one
    # is set its bearing is projected into the image and used to anchor the
    # pixel-space A* goal, so the reactive driver steers towards it instead of
    # only following the drivable corridor.  Without a goal the node behaves
    # exactly as before (purely reactive).
    goal_topic: str = "/reactive_driver/goal"
    goal_frame: str = "odom"
    # Horizontal FOV of the RGB camera (deg), used for the bearing -> column
    # projection.  Isaac cam2: fx = 245.33 at 640 px -> 2*atan(320/245.33).
    camera_hfov_deg: float = 105.0
    # Consider the goal reached (and stop) within this distance, in metres.
    goal_reached_dist: float = 1.0


@dataclass
class BridgeStats:
    frames_seen: int = 0
    frames_published: int = 0
    frames_rejected: int = 0
    last_reject_reason: str = ""
    last_cost_summary: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "frames_seen": self.frames_seen,
            "frames_published": self.frames_published,
            "frames_rejected": self.frames_rejected,
            "last_reject_reason": self.last_reject_reason,
            "last_cost_summary": self.last_cost_summary,
        }
