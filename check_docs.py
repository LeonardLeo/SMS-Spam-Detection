"""Check local README links and SVG structure."""
from pathlib import Path
import re
from urllib.parse import unquote
import xml.etree.ElementTree as ET
root = Path(__file__).resolve().parent
readme = (root / "README.md").read_text(encoding="utf-8")
targets = re.findall(r"\]\(([^)\s]+)\)", readme) + re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', readme)
for target in targets:
    if target.startswith(("https://", "http://", "#", "mailto:")):
        continue
    path = root / unquote(target.split("#", 1)[0])
    assert path.exists(), f"Missing linked file: {target}"
    if path.suffix == ".svg":
        node = ET.parse(path).getroot()
        assert node.tag.endswith("svg") and "viewBox" in node.attrib
print("README local links and SVG structure passed.")
