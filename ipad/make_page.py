"""Writes index.html: the page's tag pictures come from arm/ipad.py, so page and camera code cannot disagree."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "arm"))
import ipad  # noqa: E402
from photo import tag_bits  # noqa: E402

tags = [dict(id=i, x=c[0], y=c[1], bits=tag_bits(i).ravel().tolist()) for i, c in ipad.TAGS.items()]
(HERE / "index.html").write_text((HERE / "template.html").read_text().replace("/*TAGS*/[]", json.dumps(tags, separators=(",", ":"))).replace("/*TAG_MM*/0", str(ipad.TAG_MM)))
