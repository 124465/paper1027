#!/usr/bin/env python3
"""Send a multilingual text command to the running semantic task node."""

from __future__ import print_function

import argparse
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import rospy
from std_msgs.msg import String


def main():
    parser = argparse.ArgumentParser(
        description="Send a Chinese, English, or Russian semantic navigation command."
    )
    parser.add_argument("command", nargs="+", help="natural-language navigation command")
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="return after publishing instead of waiting for task completion",
    )
    args = parser.parse_args()
    command = " ".join(args.command)

    rospy.init_node("semantic_nav_cli", anonymous=True, disable_signals=True)
    pub = rospy.Publisher("/semantic_nav/command", String, queue_size=1)
    state = {"value": None}
    rospy.Subscriber(
        "/semantic_nav/state",
        String,
        lambda msg: state.update(value=msg.data),
        queue_size=1,
    )

    deadline = time.time() + 15.0
    while pub.get_num_connections() == 0 and time.time() < deadline:
        time.sleep(0.1)
    if pub.get_num_connections() == 0:
        raise SystemExit(
            "No semantic task node is listening on /semantic_nav/command. "
            "Start semantic_task_node.py first."
        )

    time.sleep(0.2)
    previous_state = state["value"]
    pub.publish(String(data=command))
    print("Sent: {}".format(command))
    if args.no_wait:
        return

    deadline = time.time() + 5400.0
    saw_running = False
    while not rospy.is_shutdown() and time.time() < deadline:
        current = state["value"]
        if current and current.startswith("RUNNING:"):
            saw_running = True
            print("\r{}".format(current), end="", flush=True)
        elif current and current != previous_state:
            if saw_running or current.startswith(("FAILED:", "CANCELLED")):
                print("\n{}".format(current))
                return 0 if current.startswith("SUCCEEDED:") else 1
        time.sleep(0.25)

    print("\nTimed out waiting for task state.")
    return 2


if __name__ == "__main__":
    sys.exit(main() or 0)
