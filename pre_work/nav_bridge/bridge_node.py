#!/usr/bin/env python3
"""ROS 1 node: RGB + depth -> semantic point cloud for Offroad-Nav.

Publishes ``sensor_msgs/PointCloud2`` on ``~output_topic``
(default ``/semantic_costmap/points``) carrying XYZ plus an ``rgb`` field whose
grey value encodes the navigation cost (0 = preferred, 255 = impassable).

Consumed by ``elevation_mapping_cupy`` via ``barakuda_bringup``'s
``config/vln/emc_setup.yaml``, so the rest of the Offroad-Nav stack
(move_base_flex, TEB, costmaps) runs unchanged.

Perception logic lives in :mod:`nav_bridge.pipeline` and is unit-tested without
ROS. The separate :mod:`nav_bridge.semantic_task_node` owns task-level ROS
actions and never publishes velocity commands.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import rospy
import message_filters
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from sensor_msgs import point_cloud2
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String
from cv_bridge import CvBridge

from nav_bridge.config import BridgeConfig, BridgeStats
from nav_bridge.pipeline import SemanticCostPipeline, load_model_from_checkpoint
from nav_bridge.pointcloud import PinholeIntrinsics
from nav_bridge.semantic_targeting import detect_target_point
from navigation.label_mapping import load_navigation_config


def _resolve_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


class SemanticBridgeNode:
    def __init__(self):
        self.cfg = BridgeConfig()
        self._load_params()
        self.stats = BridgeStats()
        self.bridge = CvBridge()
        self.intrinsics = None
        self._lock = threading.Lock()
        self._preference_lock = threading.Lock()
        self._preferred_surface = None
        self._last_publish = 0.0
        self._last_target_publish = 0.0

        rospy.loginfo("[nav_bridge] loading checkpoint %s", self.cfg.checkpoint)
        model, label_values, ckpt = load_model_from_checkpoint(
            self.cfg.checkpoint, device=self.cfg.model_device
        )
        nav_config = load_navigation_config(_resolve_path(self.cfg.navigation_config))
        self.navigation_config = nav_config

        self.pipeline = SemanticCostPipeline(
            model=model,
            label_values=label_values,
            navigation_config=nav_config,
            device=self.cfg.model_device,
            image_size=int(ckpt.get("image_size", self.cfg.seg_image_size)),
            stride=self.cfg.stride,
            min_depth=self.cfg.min_depth,
            max_depth=self.cfg.max_depth,
            drop_ceiling=self.cfg.drop_ceiling,
            min_points=self.cfg.min_points,
        )
        rospy.loginfo(
            "[nav_bridge] model=%s classes=%d device=%s stride=%d",
            ckpt["model_name"], len(label_values), self.cfg.model_device, self.cfg.stride,
        )

        self.pub = rospy.Publisher(self.cfg.output_topic, PointCloud2, queue_size=1)
        self.stats_pub = rospy.Publisher(
            self.cfg.output_topic.rstrip("/") + "/stats", String, queue_size=1
        )
        self.target_pub = rospy.Publisher(
            "/semantic_nav/target/building", PointStamped, queue_size=1
        )
        self.preference_sub = rospy.Subscriber(
            "/semantic_nav/preferred_surface",
            String,
            self._on_preferred_surface,
            queue_size=1,
        )

        self.info_sub = rospy.Subscriber(
            self.cfg.camera_info_topic, CameraInfo, self._on_camera_info, queue_size=1
        )

        rgb_sub = message_filters.Subscriber(self.cfg.rgb_topic, Image, queue_size=1)
        depth_sub = message_filters.Subscriber(self.cfg.depth_topic, Image, queue_size=1)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub], queue_size=5, slop=0.05
        )
        self.sync.registerCallback(self._on_frame)

        rospy.loginfo(
            "[nav_bridge] rgb=%s depth=%s info=%s -> %s",
            self.cfg.rgb_topic, self.cfg.depth_topic,
            self.cfg.camera_info_topic, self.cfg.output_topic,
        )

    def _on_preferred_surface(self, msg):
        surface = msg.data.strip().lower() or None
        if surface not in (None, "grass"):
            rospy.logwarn("[nav_bridge] unsupported preferred surface %r; clearing", surface)
            surface = None
        with self._preference_lock:
            self._preferred_surface = surface
        rospy.loginfo("[nav_bridge] route preference: %s", surface or "default")

    # ------------------------------------------------------------------ params
    def _load_params(self):
        c = self.cfg
        c.rgb_topic = rospy.get_param("~rgb_topic", c.rgb_topic)
        c.depth_topic = rospy.get_param("~depth_topic", c.depth_topic)
        c.camera_info_topic = rospy.get_param("~camera_info_topic", c.camera_info_topic)
        c.output_topic = rospy.get_param("~output_topic", c.output_topic)
        c.checkpoint = _resolve_path(rospy.get_param("~checkpoint", c.checkpoint))
        c.navigation_config = rospy.get_param("~navigation_config", c.navigation_config)
        c.model_device = rospy.get_param("~device", c.model_device)
        c.stride = int(rospy.get_param("~stride", c.stride))
        c.min_depth = float(rospy.get_param("~min_depth", c.min_depth))
        c.max_depth = float(rospy.get_param("~max_depth", c.max_depth))
        c.max_rate_hz = float(rospy.get_param("~max_rate_hz", c.max_rate_hz))
        c.min_points = int(rospy.get_param("~min_points", c.min_points))
        c.fallback_hfov_deg = float(rospy.get_param("~fallback_hfov_deg", c.fallback_hfov_deg))
        c.usd_stage = rospy.get_param("~usd_stage", c.usd_stage)
        c.usd_camera_prim = rospy.get_param("~usd_camera_prim", c.usd_camera_prim)
        c.output_frame_id = rospy.get_param("~output_frame_id", c.output_frame_id)

        ceiling = rospy.get_param("~drop_ceiling", c.drop_ceiling)
        c.drop_ceiling = None if ceiling is None or float(ceiling) <= 0 else float(ceiling)

    # ------------------------------------------------------------- callbacks
    def _on_camera_info(self, msg):
        if self.intrinsics is None:
            self.intrinsics = PinholeIntrinsics.from_camera_info(msg)
            if not self.intrinsics.is_valid():
                rospy.logwarn("[nav_bridge] camera_info has invalid fx/fy, ignoring")
                self.intrinsics = None
                return
            rospy.loginfo(
                "[nav_bridge] intrinsics fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
                self.intrinsics.fx, self.intrinsics.fy,
                self.intrinsics.cx, self.intrinsics.cy,
            )

    def _on_frame(self, rgb_msg, depth_msg):
        self.stats.frames_seen += 1

        # Rate limit: the depth sensor may run faster than our model.
        now = time.time()
        if self.cfg.max_rate_hz > 0 and (now - self._last_publish) < (1.0 / self.cfg.max_rate_hz):
            return

        if self.intrinsics is None:
            # Fall back to a guess rather than dropping every frame forever; the
            # warning fires once so the operator sees why geometry may be off.
            self._fallback_intrinsics(rgb_msg)
            if self.intrinsics is None:
                return

        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="32FC1")
        except Exception as exc:  # cv_bridge raises a wide range of types
            self._reject(f"cv_bridge: {exc}")
            return

        if depth.shape[:2] != rgb.shape[:2]:
            self._reject(f"shape mismatch rgb={rgb.shape[:2]} depth={depth.shape[:2]}")
            return

        try:
            with self._preference_lock:
                preferred_surface = self._preferred_surface
            with self._lock:
                result = self.pipeline.run(
                    rgb,
                    depth,
                    self.intrinsics,
                    preferred_surface=preferred_surface,
                )
        except Exception as exc:
            self._reject(f"pipeline: {exc}")
            return

        if not result.ok:
            self._reject(result.reason)
            return

        frame_id = self.cfg.output_frame_id or depth_msg.header.frame_id or rgb_msg.header.frame_id
        self._publish(result, frame_id, depth_msg.header.stamp)
        self._publish_target_observation(
            result.raw_classes, depth, self.intrinsics, depth_msg
        )
        self._last_publish = now

    # -------------------------------------------------------------- helpers
    def _publish_target_observation(self, raw_classes, depth, intrinsics, depth_msg):
        now = time.time()
        if now - self._last_target_publish < 0.5:
            return
        self._last_target_publish = now
        if not depth_msg.header.frame_id:
            rospy.logwarn_throttle(10.0, "[nav_bridge] target observation has no frame_id")
            return
        try:
            detection = detect_target_point(
                raw_classes,
                depth,
                intrinsics,
                self.navigation_config,
                target_name="building",
                min_depth=self.cfg.min_depth,
                max_depth=self.cfg.max_depth,
            )
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "[nav_bridge] target detection failed: %s", exc)
            return
        if detection is None:
            return
        xyz, pixels, median_depth = detection
        msg = PointStamped()
        msg.header = depth_msg.header
        msg.point.x = float(xyz[0])
        msg.point.y = float(xyz[1])
        msg.point.z = float(xyz[2])
        self.target_pub.publish(msg)
        rospy.loginfo_throttle(
            5.0,
            "[nav_bridge] building visible: %d pixels, depth %.1fm",
            pixels,
            median_depth,
        )

    _warned_fallback = False

    def _try_usd_intrinsics(self, width: int, height: int) -> bool:
        """Read exact intrinsics from the Isaac USD stage.

        Isaac's ``SensorGraph`` for this robot publishes no ``camera_info``, but
        the stage itself carries ``focalLength`` and the aperture sizes, which
        fully determine the pinhole model. Reading them is exact -- unlike
        guessing a field of view, which would scale every point incorrectly.
        """
        if not self.cfg.usd_stage:
            return False

        from nav_bridge.usd_intrinsics import intrinsics_for

        stage_path = _resolve_path(self.cfg.usd_stage)
        if not os.path.exists(stage_path):
            rospy.logwarn("[nav_bridge] ~usd_stage set but not found: %s", stage_path)
            return False

        try:
            info, intrinsics = intrinsics_for(
                stage_path, width, height, camera_name=self.cfg.usd_camera_prim
            )
        except Exception as exc:
            rospy.logwarn("[nav_bridge] could not read intrinsics from %s: %s",
                          stage_path, exc)
            return False

        self.intrinsics = intrinsics
        rospy.loginfo(
            "[nav_bridge] intrinsics from USD %s (%s): f=%.2fmm hfov=%.1fdeg "
            "-> fx=%.2f cx=%.2f cy=%.2f at %dx%d",
            os.path.basename(stage_path), info.prim_path.split("/")[-1],
            info.focal_length_mm, info.hfov_deg,
            intrinsics.fx, intrinsics.cx, intrinsics.cy, width, height,
        )
        return True

    def _fallback_intrinsics(self, rgb_msg):
        if self._warned_fallback:
            return
        self._warned_fallback = True
        height, width = rgb_msg.height, rgb_msg.width
        if width <= 0 or height <= 0:
            rospy.logerr("[nav_bridge] no camera_info, no USD stage and empty image; "
                         "cannot determine intrinsics")
            return

        # Best option: the USD stage (exact).
        if self._try_usd_intrinsics(width, height):
            return

        # Last resort: a guessed FOV. Loud, because geometry will be scaled wrong.
        self.intrinsics = PinholeIntrinsics.from_fov(width, height, self.cfg.fallback_hfov_deg)
        rospy.logwarn(
            "[nav_bridge] NO reliable intrinsics: %s absent and ~usd_stage not usable. "
            "Guessing hfov=%.1f deg (fx=%.1f). Point cloud geometry will be scaled "
            "incorrectly -- set ~usd_stage to the scene .usd to fix this.",
            self.cfg.camera_info_topic, self.cfg.fallback_hfov_deg, self.intrinsics.fx,
        )

    def _reject(self, reason):
        self.stats.frames_rejected += 1
        self.stats.last_reject_reason = reason
        if self.stats.frames_rejected % 20 == 1:
            rospy.logwarn_throttle(5.0, "[nav_bridge] rejected frame: %s", reason)

    def _publish(self, result, frame_id, stamp):
        header_frame = frame_id or "camera"
        # ``create_cloud`` expects sensor_msgs.msg.PointField objects, not
        # PointCloud2.Field, and its byte_offsets are computed by the helper
        # itself -- passing explicit offsets is not supported.
        fields = [
            PointField("x", 0, PointField.FLOAT32, 1),
            PointField("y", 4, PointField.FLOAT32, 1),
            PointField("z", 8, PointField.FLOAT32, 1),
            PointField("rgb", 12, PointField.FLOAT32, 1),
        ]
        # Pack the 3 grey bytes into a single float32 'rgb' field, which is the
        # layout PCL/elevation_mapping_cupy expects.
        rgb_u32 = (
            (result.rgb[:, 0].astype(np.uint32) << 16)
            | (result.rgb[:, 1].astype(np.uint32) << 8)
            | result.rgb[:, 2].astype(np.uint32)
        )
        rgb_f32 = rgb_u32.view(np.float32)

        # ``create_cloud`` skips non-finite points, so build the structured
        # array it wants and let it do the serialisation.
        points = np.empty(
            result.points.shape[0],
            dtype=[("x", np.float32), ("y", np.float32), ("z", np.float32), ("rgb", np.float32)],
        )
        points["x"] = result.points[:, 0]
        points["y"] = result.points[:, 1]
        points["z"] = result.points[:, 2]
        points["rgb"] = rgb_f32

        header = rospy.Header(frame_id=header_frame, stamp=stamp)
        msg = point_cloud2.create_cloud(header, fields, points)
        self.pub.publish(msg)
        self.stats.frames_published += 1
        self.stats.last_cost_summary = result.stats
        self.stats_pub.publish(String(data=str(self.stats.as_dict())))


def main():
    rospy.init_node("semantic_costmap_bridge")
    node = SemanticBridgeNode()
    rospy.on_shutdown(lambda: rospy.loginfo("[nav_bridge] final stats: %s", node.stats.as_dict()))
    rospy.spin()


if __name__ == "__main__":
    main()
