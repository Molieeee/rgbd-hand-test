import unittest

import numpy as np

from render.tool_rack import ToolRack


class FakeVisualizer:
    def __init__(self):
        self.added = set()
        self.updated = set()

    def add_geometry(self, geometry, reset_bounding_box=False):
        self.added.add(id(geometry))

    def remove_geometry(self, geometry, reset_bounding_box=False):
        self.added.discard(id(geometry))

    def update_geometry(self, geometry):
        self.updated.add(id(geometry))


class ToolRackTests(unittest.TestCase):
    def test_hover_select_release_and_reset(self):
        vis = FakeVisualizer()
        rack = ToolRack(vis, table_top=.18, table_center_z=.55)
        rack.add()
        positions = rack.tool_positions()
        self.assertIn("knife", positions)
        self.assertIn(id(rack.tools["knife"].mesh), vis.added)

        point = positions["knife"] + np.array([.001, 0.0, 0.0])
        self.assertEqual(rack.set_pointer(point), "knife")
        self.assertEqual(rack.hovered, "knife")
        self.assertEqual(rack.select("knife"), "knife")
        self.assertEqual(rack.selected, "knife")

        rack.reset()
        self.assertIsNone(rack.hovered)
        self.assertIsNone(rack.selected)


if __name__ == "__main__":
    unittest.main()
