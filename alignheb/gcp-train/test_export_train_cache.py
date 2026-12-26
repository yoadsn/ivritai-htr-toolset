import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location("export_train_cache", Path(__file__).with_name("export_train_cache.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def check_export(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    data = bytes(range(256)) * 6
    (source / "ink.f32").write_bytes(data)
    metadata = dict(version=3, height=96, dtype="float32", size=384, lines=[
        dict(split="later", offset=0, width=1),
        dict(split="train", offset=96, width=1),
        dict(split="other", offset=192, width=1),
        dict(split="train", offset=288, width=1),
    ])
    (source / "cache.json").write_text(json.dumps(metadata))
    dest = tmp_path / "train"
    module.export(source, dest)
    exported = json.loads((dest / "cache.json").read_text())
    assert [x["offset"] for x in exported["lines"]] == [0, 96]
    assert all(x["split"] == "train" for x in exported["lines"])
    assert exported["size"] == 192
    assert (dest / "ink.f32").read_bytes() == data[384:768] + data[1152:1536]
    assert (source / "ink.f32").read_bytes() == data
    try:
        module.export(source, dest)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing destination should be rejected")


class ExportTest(unittest.TestCase):
    def test_export_only_training_records(self):
        with tempfile.TemporaryDirectory() as temp:
            check_export(Path(temp))


if __name__ == "__main__":
    unittest.main()
