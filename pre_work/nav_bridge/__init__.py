"""Rosbridge between the semantic segmentation model and Offroad-Nav.

Design note
-----------
Everything in this package is split into two layers on purpose:

* **Core geometry** (:mod:`nav_bridge.pointcloud`, :mod:`nav_bridge.grid`) is pure
  NumPy.  It has no ROS dependency, so it can be developed and unit-tested on a
  laptop that has no ROS installation (which is the case for this project's
  development machine).
* **ROS glue** (:mod:`nav_bridge.bridge_node`) imports ``rospy`` lazily and is
  only executed on the GPU machine that runs Isaac Sim.

This split is what lets ``pytest`` cover the maths locally while the node still
runs unchanged inside the ROS Noetic container.
"""

__all__ = ["pointcloud", "grid", "bridge_node", "config"]
