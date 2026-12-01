#!/usr/bin/env python3
"""ROS 1 node: RGB -> semantic cost -> pixel-space A* -> ``/cmd_vel``.

This drives the robot with pre_work's **own** planner
(:mod:`navigation.local_planner` + :mod:`navigation.decision_policy`), instead
of feeding a cost map to Offroad-Nav's nav_stack.  It exists so the planner can
be validated end-to-end in the Isaac scene.

.. warning::
   This node publishes ``/cmd_vel`` itself.  Do **not** run it at the same time
   as ``barakuda_bringup vln_bringup.launch`` (or any other controller): two
   publishers on ``/cmd_vel`` will fight each other.

Unlike :mod:`nav_bridge.bridge_node` this node needs **no depth and no camera
intrinsics** -- the planner works entirely in image (pixel) space, so a single
RGB stream is enough.

Pipeline
--------
1. ``/cam2/rgb`` -> segmentation -> RUGD class ids ``(S, S)``
2. class ids -> navigation config -> cost map ``(S, S)``
3. optional ``/reactive_driver/goal`` (``geometry_msgs/PoseStamped``) -> TF
   bearing -> image column, used to anchor the pixel-space goal at a map-frame
   waypoint; the node then stops once within ``goal_reached_dist``.  With no
   goal it behaves exactly as before (purely reactive).
4. cost map -> ``plan_local_path`` (start = bottom band, goal = far band)
5. path -> ``decide_action`` -> forward / turn_left / turn_right / stop
6. action -> ``geometry_msgs/Twist`` on ``/cmd_vel``
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import rospy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from nav_bridge.config import ReactiveConfig
from nav_bridge.pipeline import SemanticCostPipeline, load_model_from_checkpoint
from navigation.cost_map import build_navigation_targets
from navigation.decision_policy import decide_action
from navigation.label_mapping import build_navigation_lookups, load_navigation_config
from navigation.local_planner import plan_local_path


def _resolve_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class ReactiveDriverNode:
    """Perception -> plan -> cmd_vel, all without Offroad-Nav's nav_stack."""

    def __init__(self):
        self.cfg = ReactiveConfig()
        self._load_params()

        self.bridge = CvBridge()
        self._lock = threading.Lock()
        self._cmd = Twist()
        self._last_frame_time = 0.0
        self._last_plan_time = 0.0
        self._frames_seen = 0
        self._plans_ok = 0
        self._plans_failed = 0
        self._last_action = "init"
        self._goal = None          # (frame_id, x, y) of the live waypoint, or None
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer)

        rospy.loginfo("[reactive] loading checkpoint %s", self.cfg.checkpoint)
        model, label_values, ckpt = load_model_from_checkpoint(
            self.cfg.checkpoint, device=self.cfg.model_device
        )
        self.nav_config = load_navigation_config(_resolve_path(self.cfg.navigation_config))
        # Reuse the project pipeline for preprocessing + model inference so this
        # node can never disagree with the offline evaluation about the input.
        self.pipeline = SemanticCostPipeline(
            model=model,
            label_values=label_values,
            navigation_config=self.nav_config,
            device=self.cfg.model_device,
            image_size=int(ckpt.get("image_size", self.cfg.seg_image_size)),
        )
        self.nav_lookups = build_navigation_lookups(
            self.nav_config, label_values=label_values
        )

        self.pub = rospy.Publisher(self.cfg.cmd_vel_topic, Twist, queue_size=1)
        self.sub = rospy.Subscriber(
            self.cfg.rgb_topic, Image, self._on_image, queue_size=1
        )
        self.goal_sub = rospy.Subscriber(
            self.cfg.goal_topic, PoseStamped, self._on_goal, queue_size=1
        )
        self.timer = rospy.Timer(
            rospy.Duration(1.0 / self.cfg.publish_rate_hz), self._on_timer
        )
        rospy.on_shutdown(self._on_shutdown)

        rospy.loginfo(
            "[reactive] rgb=%s -> %s device=%s forward=%.2f max_w=%.2f "
            "plan_rate=%.1fHz publish_rate=%.1fHz goal=%s",
            self.cfg.rgb_topic, self.cfg.cmd_vel_topic, self.cfg.model_device,
            self.cfg.forward_speed, self.cfg.max_angular,
            self.cfg.max_rate_hz, self.cfg.publish_rate_hz, self.cfg.goal_topic,
        )

    # ------------------------------------------------------------------ params
    def _load_params(self):
        c = self.cfg
        c.rgb_topic = rospy.get_param("~rgb_topic", c.rgb_topic)
        c.cmd_vel_topic = rospy.get_param("~cmd_vel_topic", c.cmd_vel_topic)
        c.checkpoint = _resolve_path(rospy.get_param("~checkpoint", c.checkpoint))
        c.navigation_config = rospy.get_param("~navigation_config", c.navigation_config)
        c.model_device = rospy.get_param("~device", c.model_device)
        c.obstacle_threshold = int(
            rospy.get_param("~obstacle_threshold", c.obstacle_threshold)
        )
        c.max_rate_hz = float(rospy.get_param("~max_rate_hz", c.max_rate_hz))
        c.plan_downsample = int(
            rospy.get_param("~plan_downsample", c.plan_downsample)
        )
        c.publish_rate_hz = float(rospy.get_param("~publish_rate_hz", c.publish_rate_hz))
        c.forward_speed = float(rospy.get_param("~forward_speed", c.forward_speed))
        c.max_angular = float(rospy.get_param("~max_angular", c.max_angular))
        c.heading_gain = float(rospy.get_param("~heading_gain", c.heading_gain))
        c.stop_on_stale_sec = float(
            rospy.get_param("~stop_on_stale_sec", c.stop_on_stale_sec)
        )
        c.goal_topic = rospy.get_param("~goal_topic", c.goal_topic)
        c.goal_frame = rospy.get_param("~goal_frame", c.goal_frame)
        c.camera_hfov_deg = float(
            rospy.get_param("~camera_hfov_deg", c.camera_hfov_deg)
        )
        c.goal_reached_dist = float(
            rospy.get_param("~goal_reached_dist", c.goal_reached_dist)
        )

    # -------------------------------------------------------------------- goal
    def _on_goal(self, msg):
        frame = msg.header.frame_id or self.cfg.goal_frame
        self._goal = (frame, float(msg.pose.position.x), float(msg.pose.position.y))
        rospy.loginfo(
            "[reactive] new goal (%.2f, %.2f) in %s",
            msg.pose.position.x, msg.pose.position.y, frame,
        )

    def _goal_geometry(self, width):
        """Return ``(distance, target_col)`` for the live goal, or ``None``.

        The goal is resolved relative to ``base_link`` through TF; its bearing
        (positive = left of the robot) is then projected onto the image plane so
        the pixel-space planner can be steered towards it.
        """
        if self._goal is None:
            return None
        frame, gx, gy = self._goal
        try:
            tf = self._tf_buffer.lookup_transform(
                frame, "base_link", rospy.Time(0), rospy.Duration(0.1)
            )
        except Exception as exc:  # TF not available yet / frame unknown
            rospy.logwarn_throttle(5.0, "[reactive] goal TF %s <- base_link: %s", frame, exc)
            return None

        rx = tf.transform.translation.x
        ry = tf.transform.translation.y
        q = tf.transform.rotation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        dx, dy = gx - rx, gy - ry
        distance = math.hypot(dx, dy)
        forward = math.cos(yaw) * dx + math.sin(yaw) * dy   # +x is robot forward
        left = -math.sin(yaw) * dx + math.cos(yaw) * dy     # +y is robot left
        if forward == 0.0 and left == 0.0:
            return distance, width / 2.0
        bearing = math.atan2(left, forward)                 # positive = left
        fx_px = 0.5 * width / math.tan(math.radians(self.cfg.camera_hfov_deg) / 2.0)
        col = 0.5 * width - fx_px * math.tan(bearing)
        return distance, max(0.0, min(width - 1.0, col))

    @staticmethod
    def _downsample_cost(cost, factor):
        """Block-max downsample the cost map so obstacles survive the reduction."""
        if factor <= 1:
            return cost
        height, width = cost.shape
        height = (height // factor) * factor
        width = (width // factor) * factor
        cropped = cost[:height, :width]
        return cropped.reshape(
            height // factor, factor, width // factor, factor
        ).max(axis=(1, 3))

    # ------------------------------------------------------------------- frame
    def _on_image(self, msg):
        now = time.time()
        self._frames_seen += 1

        # Rate limit: segmentation + A* are far slower than the RGB stream.
        if self.cfg.max_rate_hz > 0 and (now - self._last_plan_time) < (
            1.0 / self.cfg.max_rate_hz
        ):
            return

        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception as exc:  # cv_bridge raises a wide range of types
            rospy.logwarn_throttle(5.0, "[reactive] cv_bridge: %s", exc)
            return

        try:
            raw_classes = self.pipeline.predict_classes(rgb)
            targets = build_navigation_targets(
                raw_classes, self.nav_lookups, self.nav_config
            )
            # A live goal steers the image-space planner and also ends the run.
            target_col = None
            if self._goal is not None:
                geometry = self._goal_geometry(targets["cost"].shape[1])
                if geometry is not None:
                    distance, target_col = geometry
                    if distance <= self.cfg.goal_reached_dist:
                        with self._lock:
                            self._cmd = Twist()
                            self._last_frame_time = now
                        self._last_plan_time = now
                        self._last_action = "goal_reached"
                        rospy.loginfo_throttle(
                            5.0, "[reactive] goal reached (%.2f m) - stopping", distance
                        )
                        return
            # A* is pure Python: a 512x512 plan takes ~5 s, far too slow for
            # closed-loop control, so plan on a block-max downsampled copy.
            factor = max(1, int(self.cfg.plan_downsample))
            cost = self._downsample_cost(targets["cost"], factor)
            if target_col is not None:
                target_col /= factor
            plan = plan_local_path(
                cost,
                obstacle_threshold=self.cfg.obstacle_threshold,
                target_col=target_col,
            )
            action = decide_action(plan["path_points"])
        except Exception as exc:
            # Whole frame blocked / no drivable pixel: treat as "cannot plan",
            # keep the watchdog in charge rather than freezing on a stale cmd.
            self._plans_failed += 1
            rospy.logwarn_throttle(5.0, "[reactive] plan failed: %s", exc)
            return

        cmd = self._to_twist(action)
        with self._lock:
            self._cmd = cmd
            self._last_frame_time = now
        self._last_plan_time = now
        self._plans_ok += 1
        self._last_action = action.get("action", "?")

    # ----------------------------------------------------------------- control
    def _to_twist(self, action: dict) -> Twist:
        """Map a decision-policy action to a velocity command.

        ``heading_deg`` is signed with the path bending to the **right** as
        positive (see :mod:`navigation.decision_policy`), and ROS ``angular.z``
        is positive counter-clockwise (left), hence the sign flip.
        """
        cmd = Twist()
        if action.get("action") == "stop":
            return cmd

        heading = math.radians(float(action.get("heading_deg", 0.0)))
        # Steer proportionally, but stop advancing once the target is behind the
        # 90-degree mark (cos <= 0) so the robot pivots in place instead.
        cmd.angular.z = _clamp(
            -self.cfg.heading_gain * heading, -self.cfg.max_angular, self.cfg.max_angular
        )
        cmd.linear.x = self.cfg.forward_speed * max(0.0, math.cos(heading))
        return cmd

    def _on_timer(self, _event):
        """Publish at a fixed rate, with a stale-frame watchdog that stops."""
        now = time.time()
        with self._lock:
            cmd = self._cmd
            stale = (
                self._last_frame_time == 0.0
                or (now - self._last_frame_time) > self.cfg.stop_on_stale_sec
            )
        self.pub.publish(Twist() if stale else cmd)

    def _on_shutdown(self):
        for _ in range(5):  # make sure the base sees a zero command
            self.pub.publish(Twist())
            time.sleep(0.05)
        rospy.loginfo(
            "[reactive] final stats: frames_seen=%d plans_ok=%d plans_failed=%d last_action=%s",
            self._frames_seen, self._plans_ok, self._plans_failed, self._last_action,
        )


def main():
    rospy.init_node("reactive_driver")
    ReactiveDriverNode()
    rospy.spin()


if __name__ == "__main__":
    main()
