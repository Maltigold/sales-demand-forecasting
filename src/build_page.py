"""Write docs/index.html (the interactive results page) from reports/forecast.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "reports/forecast.json").read_text())
html = (ROOT / "src/page_template.html").read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs/index.html").write_text(html)
print("wrote docs/index.html")
