#!/usr/bin/env python3
"""ROS task layer: multilingual text -> semantic target -> existing MBF stack."""

from __future__ import annotations

import math
import os
import sys
import threading
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import actionlib
import rospy
import tf
from geometry_msgs.msg import PointStamped, PoseStamped
from mbf_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from tf.transformations import euler_from_quaternion, quaternion_from_euler

from nav_bridge.semantic_tasks import parse_navigation_command


class SemanticTaskNode:
    def __init__(self):
        self.map_frame = rospy.get_param("~map_frame", "map")
        self.target_topic = rospy.get_param(
            "~target_topic", "/semantic_nav/target/building"
        )
        self.command_topic = rospy.get_param("~command_topic", "/semantic_nav/command")
        self.odom_topic = rospy.get_param("~odom_topic", "/imu/odometry")
        self.approach_distance = float(rospy.get_param("~approach_distance", 2.5))
        self.observation_timeout = float(rospy.get_param("~observation_timeout", 2.0))
        self.scan_turn_timeout = float(rospy.get_param("~scan_turn_timeout", 30.0))
        self.task_wall_timeout = float(rospy.get_param("~task_wall_timeout", 5400.0))

        self.state_pub = rospy.Publisher(
            "/semantic_nav/state", String, queue_size=1, latch=True
        )
        self.preference_pub = rospy.Publisher(
            "/semantic_nav/preferred_surface", String, queue_size=1, latch=True
        )
        self.tf_listener = tf.TransformListener()
        self.client = actionlib.SimpleActionClient(
            "/move_base_flex/move_base", MoveBaseAction
        )

        self._lock = threading.RLock()
        self._target_map = None
        self._target_seen_at = 0.0
        self._robot_pose = None
        self._cancel_event = threading.Event()
        self._worker = None

        self.target_sub = rospy.Subscriber(
            self.target_topic, PointStamped, self._on_target, queue_size=1
        )
        self.odom_sub = rospy.Subscriber(
            self.odom_topic, Odometry, self._on_odometry, queue_size=1
        )
        self.command_sub = rospy.Subscriber(
            self.command_topic, String, self._on_command, queue_size=4
        )
        self._set_state("IDLE")
        rospy.loginfo(
            "[semantic_nav] ready; publish text to %s (action server /move_base_flex/move_base)",
            self.command_topic,
        )

    def _set_state(self, value):
        self.state_pub.publish(String(data=value))
        rospy.loginfo("[semantic_nav] %s", value)

    def _on_target(self, msg):
        try:
            target = self.tf_listener.transformPoint(self.map_frame, msg)
        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as exc:
            rospy.logwarn_throttle(5.0, "[semantic_nav] cannot transform target to map: %s", exc)
            return
        with self._lock:
            self._target_map = (
                float(target.point.x),
                float(target.point.y),
                float(target.point.z),
            )
            self._target_seen_at = time.time()

    def _on_odometry(self, msg):
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose = msg.pose.pose
        try:
            if pose.header.frame_id and pose.header.frame_id != self.map_frame:
                pose = self.tf_listener.transformPose(self.map_frame, pose)
        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as exc:
            rospy.logwarn_throttle(5.0, "[semantic_nav] cannot transform odometry to map: %s", exc)
            return
        with self._lock:
            self._robot_pose = pose

    def _fresh_target(self):
        with self._lock:
            if (
                self._target_map is not None
                and time.time() - self._target_seen_at <= self.observation_timeout
            ):
                return self._target_map
        return None

    def _current_pose(self):
        with self._lock:
            return self._robot_pose

    def _on_command(self, msg):
        try:
            intent = parse_navigation_command(msg.data)
        except ValueError as exc:
            self._set_state("FAILED: {}".format(exc))
            return

        if intent.action == "stop":
            self._cancel_event.set()
            self.client.cancel_goal()
            self.preference_pub.publish(String(data=""))
            self._set_state("CANCELLED: stop command received")
            return

        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                self._set_state("FAILED: another task is already running")
                return
            self._cancel_event.clear()
            self._worker = threading.Thread(
                target=self._run_task,
                args=(intent,),
                name="semantic-navigation-task",
                daemon=True,
            )
            self._worker.start()

    def _wait_for_prerequisites(self):
        deadline = time.time() + 90.0
        while not rospy.is_shutdown() and time.time() < deadline:
            if self._cancel_event.is_set():
                return False
            pose_ready = self._current_pose() is not None
            server_ready = self.client.wait_for_server(rospy.Duration(0.2))
            if pose_ready and server_ready:
                return True
            time.sleep(0.1)
        return False

    @staticmethod
    def _make_goal(x, y, yaw):
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = "map"
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = float(x)
        goal.target_pose.pose.position.y = float(y)
        q = quaternion_from_euler(0.0, 0.0, float(yaw))
        goal.target_pose.pose.orientation.x = q[0]
        goal.target_pose.pose.orientation.y = q[1]
        goal.target_pose.pose.orientation.z = q[2]
        goal.target_pose.pose.orientation.w = q[3]
        return goal

    def _scan_for_target(self):
        pose = self._current_pose()
        if pose is None:
            return None
        orientation = pose.pose.orientation
        _, _, base_yaw = euler_from_quaternion(
            [orientation.x, orientation.y, orientation.z, orientation.w]
        )
        x = pose.pose.position.x
        y = pose.pose.position.y

        for offset in (math.pi / 2.0, math.pi, -math.pi / 2.0, 0.0):
            if self._cancel_event.is_set() or rospy.is_shutdown():
                return None
            self._set_state("RUNNING: scanning for a building")
            self.client.send_goal(self._make_goal(x, y, base_yaw + offset))
            deadline = time.time() + self.scan_turn_timeout
            while time.time() < deadline and not rospy.is_shutdown():
                if self._cancel_event.is_set():
                    self.client.cancel_goal()
                    return None
                target = self._fresh_target()
                if target is not None:
                    self.client.cancel_goal()
                    return target
                if self.client.get_state() in (2, 3, 4, 5, 8, 9):
                    break
                time.sleep(0.1)
            self.client.cancel_goal()
            target = self._fresh_target()
            if target is not None:
                return target
        return None

    def _navigate_to_target(self, target):
        pose = self._current_pose()
        if pose is None:
            return False, "robot pose unavailable"
        rx = float(pose.pose.position.x)
        ry = float(pose.pose.position.y)
        tx, ty, _ = target
        dx = tx - rx
        dy = ty - ry
        distance = math.hypot(dx, dy)
        if distance < 0.1:
            return False, "target position is too close or invalid"

        # Stop short of the building surface; never command a goal inside it.
        stand_off = min(self.approach_distance, max(0.5, distance - 0.5))
        gx = tx - dx / distance * stand_off
        gy = ty - dy / distance * stand_off
        yaw = math.atan2(ty - gy, tx - gx)
        goal = self._make_goal(gx, gy, yaw)
        self._set_state(
            "RUNNING: navigating to building approach point ({:.1f}, {:.1f})".format(gx, gy)
        )
        self.client.send_goal(goal)

        deadline = time.time() + self.task_wall_timeout
        while time.time() < deadline and not rospy.is_shutdown():
            if self._cancel_event.is_set():
                self.client.cancel_goal()
                return False, "cancelled"
            pose = self._current_pose()
            if pose is not None:
                ex = pose.pose.position.x - gx
                ey = pose.pose.position.y - gy
                if math.hypot(ex, ey) <= 1.5:
                    self.client.cancel_goal()
                    return True, "approach point reached"
            state = self.client.get_state()
            if state == 3:
                return True, "MBF succeeded"
            if state in (4, 5, 8, 9):
                return False, "MBF terminal state {}".format(state)
            time.sleep(0.2)

        self.client.cancel_goal()
        return False, "navigation wall-time limit reached"

    def _run_task(self, intent):
        try:
            self.preference_pub.publish(
                String(data=intent.preferred_surface or "")
            )
            if not self._wait_for_prerequisites():
                raise RuntimeError("navigation server or robot pose unavailable")

            self._set_state("RUNNING: looking for a building")
            target = self._fresh_target()
            if target is None:
                target = self._scan_for_target()
            if target is None:
                if self._cancel_event.is_set():
                    self._set_state("CANCELLED")
                else:
                    self._set_state(
                        "FAILED: no building detected during 360-degree scan"
                    )
                return

            if self._cancel_event.is_set():
                self._set_state("CANCELLED")
                return
            success, reason = self._navigate_to_target(target)
            if success:
                self._set_state("SUCCEEDED: reached a safe approach point near the building")
            elif self._cancel_event.is_set():
                self._set_state("CANCELLED")
            else:
                self._set_state("FAILED: {}".format(reason))
        except Exception as exc:
            rospy.logerr("[semantic_nav] task failed: %s", exc)
            self._set_state("FAILED: {}".format(exc))
        finally:
            self.preference_pub.publish(String(data=""))


def main():
    rospy.init_node("semantic_task_node")
    SemanticTaskNode()
    rospy.spin()


if __name__ == "__main__":
    main()
