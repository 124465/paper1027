#!/usr/bin/env python3
"""Offline tests for multilingual semantic navigation intent and targeting."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nav_bridge.pointcloud import PinholeIntrinsics
from nav_bridge.semantic_targeting import detect_target_point
from nav_bridge.semantic_tasks import (
    apply_surface_preference,
    parse_navigation_command,
)


CONFIG = {
    "label_rules": {
        "3": {"name": "grass", "nav_class": "risky", "cost": 80},
        "4": {"name": "tree", "nav_class": "obstacle", "cost": 255},
        "12": {"name": "building", "nav_class": "obstacle", "cost": 255},
    }
}


class SemanticNavigationTests(unittest.TestCase):
    def test_chinese_command(self):
        intent = parse_navigation_command("沿着草地找到房子")
        self.assertEqual((intent.action, intent.target, intent.preferred_surface),
                         ("navigate", "building", "grass"))

    def test_english_command(self):
        intent = parse_navigation_command("Follow the grass to find the house")
        self.assertEqual((intent.action, intent.target, intent.preferred_surface),
                         ("navigate", "building", "grass"))

    def test_russian_command(self):
        intent = parse_navigation_command("Иди по траве и найди дом")
        self.assertEqual((intent.action, intent.target, intent.preferred_surface),
                         ("navigate", "building", "grass"))

    def test_stop_command(self):
        self.assertEqual(parse_navigation_command("停止任务").action, "stop")
        self.assertEqual(parse_navigation_command("Стоп").action, "stop")

    def test_unknown_target_fails_closed(self):
        with self.assertRaises(ValueError):
            parse_navigation_command("沿着草地找水")

    def test_preference_does_not_reduce_obstacle_cost(self):
        classes = np.array([[3, 4, 12, 1]], dtype=np.uint8)
        costs = np.array([[80, 255, 255, 20]], dtype=np.uint8)
        preferred = apply_surface_preference(classes, costs, CONFIG, "grass")
        np.testing.assert_array_equal(preferred, [[5, 255, 255, 20]])
        np.testing.assert_array_equal(costs, [[80, 255, 255, 20]])

    def test_building_pixels_project_to_median_camera_point(self):
        classes = np.zeros((20, 30), dtype=np.uint8)
        classes[5:15, 10:20] = 12
        depth = np.full(classes.shape, 4.0, dtype=np.float32)
        intrinsics = PinholeIntrinsics(fx=10, fy=10, cx=15, cy=10)
        found = detect_target_point(
            classes,
            depth,
            intrinsics,
            CONFIG,
            min_component_pixels=10,
        )
        self.assertIsNotNone(found)
        xyz, pixels, median_depth = found
        np.testing.assert_allclose(xyz, [-0.2, -0.2, 4.0], atol=1e-5)
        self.assertEqual(pixels, 100)
        self.assertEqual(median_depth, 4.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
