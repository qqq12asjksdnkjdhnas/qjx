import importlib.util
from pathlib import Path
import sys
import types
import unittest


class Vector:
    def __init__(self, x, y, z):
        self._x = x
        self._y = y
        self._z = z

    def x(self):
        return self._x

    def y(self):
        return self._y

    def z(self):
        return self._z


def load_read_module():
    fake_lsreader = types.ModuleType("lsreader")
    fake_lsreader.D3plotReader = object
    fake_lsreader.DataType = types.SimpleNamespace()
    fake_lsreader.D3P_Parameter = object
    sys.modules.setdefault("lsreader", fake_lsreader)
    sys.modules.setdefault("pandas", types.ModuleType("pandas"))

    module_path = Path(__file__).resolve().parents[1] / "读取.py"
    spec = importlib.util.spec_from_file_location("read_export", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReadExportSchemaTest(unittest.TestCase):
    def test_exported_node_data_includes_current_coordinates(self):
        read_export = load_read_module()

        node_data = read_export.build_node_data(
            node_ids=[101, 102],
            node_init_coords=[Vector(1.0, 2.0, 3.0), Vector(-1.0, -2.0, -3.0)],
            node_coords=[Vector(1.5, 1.0, 4.0), Vector(-0.5, -1.5, -2.0)],
            node_velocity=[Vector(0.1, 0.2, 0.3), Vector(0.4, 0.5, 0.6)],
            node_acceleration=[Vector(1.1, 1.2, 1.3), Vector(1.4, 1.5, 1.6)],
            time_step=7,
            bullet_velocity=0.05,
        )

        for column in ("current_x", "current_y", "current_z"):
            self.assertIn(column, node_data)

        self.assertEqual(node_data["current_x"], [1.5, -0.5])
        self.assertEqual(node_data["current_y"], [1.0, -1.5])
        self.assertEqual(node_data["current_z"], [4.0, -2.0])
        self.assertEqual(node_data["disp_x"], [0.5, 0.5])
        self.assertEqual(node_data["disp_y"], [-1.0, 0.5])
        self.assertEqual(node_data["disp_z"], [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
