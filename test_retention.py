import contextlib
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from bench import constrained_run, response_archive
from collect_responses import collect, verify
from test_bench import Tokenizer, result


class TestRetention(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("bench.structured_choice", side_effect=lambda choices: choices))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "pod" / ".work/responses"
        self.dest = self.root / "local"
        self.rows = [dict(uuid="one", question="test", options=["x","y"])]

    def generate(self, valid):
        llm = Mock()
        trace = result([40,41])
        final = result([65 if valid else 67])
        for output in [trace,final]:
            o = output.outputs[0]
            o.text = Tokenizer().decode(o.token_ids)
            o.stop_reason = None
        llm.generate.side_effect = [[trace],[final]]
        with contextlib.redirect_stdout(io.StringIO()):
            with response_archive("test", self.rows, ["reasoning","answer"], "rev", self.src) as save:
                constrained_run(llm, Tokenizer(), dict, self.rows, "on", 2, save)

    def copy(self):
        def fake_remote(cmd, f):
            for path in (self.root/"pod").glob(cmd.removeprefix("cat ")):
                f.write(path.read_bytes())
        with patch("collect_responses.remote", fake_remote), contextlib.redirect_stdout(io.StringIO()):
            collect(root=self.dest)

    def test_invalid_answer_survives(self):
        with self.assertRaisesRegex(ValueError, "Expected one valid"):
            self.generate(False)
        self.copy()
        path = next(self.dest.glob("*.gz"))
        self.assertFalse(json.loads(path.with_suffix(".meta").read_text())["complete"])
        with gzip.open(path, "rt") as f:
            trace, final = map(json.loads, f)
        self.assertEqual(trace["token_ids"], [40,41])
        self.assertEqual(trace["finish_reason"], "length")
        self.assertEqual(final["text"], "C")

    def test_no_overwrite_and_corruption(self):
        self.generate(True)
        self.copy()
        self.generate(True)
        self.copy()
        self.assertEqual(len(list(self.dest.glob("*.gz"))),2)
        path = next(self.dest.glob("*.gz"))
        info = json.loads(path.with_suffix(".meta").read_text())
        with self.assertRaisesRegex(ValueError,"stage"):
            verify(path, dict(info,stages=["answer","answer"]))
        with self.assertRaisesRegex(ValueError,"count"):
            verify(path, dict(info,records=3))
        path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError,"checksum"):
            self.copy()
