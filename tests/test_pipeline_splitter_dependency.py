import unittest
from pathlib import Path


class TestPipelineSplitterDependency(unittest.TestCase):
    def test_pipeline_uses_builtin_splitter_not_external_openvoice_or_melo(self):
        content = Path("clone_server/pipeline.py").read_text(encoding="utf-8")
        self.assertIn("def split_sentence", content)
        self.assertNotIn("from openvoice.utils import split_sentence", content)
        self.assertNotIn("from melo.split_utils import split_sentence", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
