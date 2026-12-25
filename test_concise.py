import json
from pathlib import Path
import struct
import tempfile
import unittest
from prepare_concise import read_header, repackage, translate


class Packaging(unittest.TestCase):
    def test_duplicate(self):
        with self.assertRaises(ValueError):
            translate({"model.a": {}, "model.language_model.a": {}})

    def test_bytes(self):
        header = {"model.a": {"dtype": "BF16", "shape": [2], "data_offsets": [0,4]},
                  "lm_head.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [4,6]},
                  "__metadata__": {"format": "pt"}}
        data = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"src", Path(tmp)/"dst"
            src.write_bytes(struct.pack("<Q",len(data)) + data + b"abcdef")
            with self.assertRaises(ValueError):
                repackage(src,dst,{})
            repackage(src,dst,{"model.language_model.a": ([2],"BF16"), "lm_head.weight": ([1],"BF16")})
            with dst.open("rb") as f:
                new = read_header(f)
                self.assertEqual(new.pop("model.language_model.a"),header.pop("model.a"))
                self.assertEqual(new,header)
                self.assertEqual(f.read(),b"abcdef")
