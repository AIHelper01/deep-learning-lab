# 改动 Notebook 或它的输入后，旧的运行结果不能被当作新结果复用。
"""Protect classroom notebooks from diagnostic reruns; detect stale execution receipts."""
from pathlib import Path
import sys
import tempfile
import unittest
import nbformat
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "english/scripts"))
from execution_inputs import can_resume, diagnostic_paths, execution_signature


class ExecutionInputsTest(unittest.TestCase):
    def make_nb(self):
        return nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell("# Class"),
            nbformat.v4.new_code_cell("print(1)", execution_count=1)])

    def test_content_not_presentation(self):
        nb = self.make_nb()
        sig = execution_signature(nb, config={})
        nb.cells[1].outputs = [nbformat.v4.new_output("stream", name="stdout", text="1")]
        nb.cells.append(nbformat.v4.new_markdown_cell("**Expected output:**", metadata={"tags":["course-expected-output"]}))
        self.assertEqual(execution_signature(nb, config={}), sig)
        nb.cells[1].source = "print(2)"
        self.assertNotEqual(execution_signature(nb, config={}), sig)

    def test_holdout_inventory_and_smoke_mode_change_signature(self):
        nb = self.make_nb()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"test.csv").write_text("42")
            before = execution_signature(nb, config={}, data_dirs=[root])
            self.assertNotEqual(before, execution_signature(nb, config={}, data_dirs=[root], env={"COURSE_SMOKE":"1"}))
            (root/"test.csv").write_text("43, 44")
            self.assertNotEqual(before, execution_signature(nb, config={}, data_dirs=[root]))

    def test_resume_requires_matching_completed_notebook_and_receipt(self):
        nb = self.make_nb()
        sig = execution_signature(nb, config={})
        rows = [{"notebook":"x", "status":"passed", "run_mode":"normal", "input_signature":sig}]
        self.assertFalse(can_resume(nb, rows, "x","normal",sig))
        nb.metadata.execution_environment = {"completed":True, "input_signature":sig}
        self.assertTrue(can_resume(nb,rows,"x","normal",sig))
        nb.cells[1].execution_count = None
        self.assertFalse(can_resume(nb,rows,"x","normal",sig))
        self.assertFalse(can_resume(nb,rows,"x","normal",None))

    def test_diagnostic_paths_never_point_to_publishable_notebook(self):
        base=Path("/repo/english")
        original=base/"03-nlp-sentiment-analysis/notebooks/03-lstm.ipynb"
        notebook, report=diagnostic_paths(original,base,"pytorch","en")
        self.assertNotEqual(notebook,original)
        self.assertEqual(notebook.parent.parent.parent,base/"outputs/notebook-smoke")
        self.assertEqual(report.parent,base/"outputs/notebook-smoke")


if __name__ == "__main__":
    unittest.main()
