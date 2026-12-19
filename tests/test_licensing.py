"""Guard source boundaries and the notices delivered with the offline viewer."""

import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class LicensingTests(unittest.TestCase):
    def test_viewer_includes_core_license(self):
        license_text = (ROOT / "LICENSE").read_text(encoding="utf-8").strip()
        self.assertIn("MIT License", license_text)
        self.assertIn("copyright notice and this permission notice", license_text)
        viewer = (ROOT / "assets/viewer.html").read_text(encoding="utf-8")
        self.assertIn(license_text, viewer)

    def test_adapter_has_license_and_terms(self):
        adapter = (ROOT / "scripts/retarget.py").read_text(encoding="utf-8")
        self.assertIn("SPDX-License-Identifier: GPL-3.0-or-later", adapter)
        terms = (ROOT / "LICENSES/GPL-3.0-or-later.txt").read_text(encoding="utf-8")
        self.assertIn("Version 3, 29 June 2007", terms)
        self.assertIn("END OF TERMS AND CONDITIONS", terms)

    def test_direct_blender_imports_stay_in_adapter(self):
        for path in (ROOT / "scripts").rglob("*.py"):
            if path == ROOT / "scripts/retarget.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotIn(
                        name.split(".")[0],
                        {"bpy", "bmesh", "mathutils", "bpy_extras"},
                        f"Review Blender integration at {path}:{node.lineno}",
                    )


if __name__ == "__main__":
    unittest.main()
