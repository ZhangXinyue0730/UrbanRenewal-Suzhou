import ast
import json
import tempfile
import unittest
from pathlib import Path

from run import ROOT, validate


class WorkflowTests(unittest.TestCase):
    def test_manifest_and_workflows(self):
        manifest = json.loads((ROOT / "inputs.json").read_text())
        for n in (1, 2, 3):
            names = manifest[str(n)]["files"]
            self.assertEqual(len(set(names)), 29 if n == 3 else 19)
            source = (ROOT / "workflows" / f"window_{n}.py").read_text()
            compile(source, f"window_{n}", "exec")
            strings = {node.value for node in ast.walk(ast.parse(source))
                       if isinstance(node, ast.Constant) and isinstance(node.value, str)}
            self.assertTrue(set(names) <= strings)
            for token in ("google.colab", "drive.mount", "/content/", "rmtree", "_install_packages"):
                self.assertNotIn(token, source)

    def test_missing_data(self):
        with tempfile.TemporaryDirectory() as d:
            for w in (1, 2, 3):
                with self.assertRaisesRegex(FileNotFoundError, "Missing inputs"):
                    validate(Path(d), w)
