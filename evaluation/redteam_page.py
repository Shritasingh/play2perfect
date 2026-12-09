"""Build the red-teaming report page from results/redteam/summary.json.

Injects the aggregated results (plus each variant's drawable geometry from
generate.py and the baseline table) into results/redteam/report_template.html
and writes results/redteam/report.html.

Usage:
    python evaluation/redteam_analyze.py && python evaluation/redteam_page.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results" / "redteam"


def _generate_module():
    p = REPO / "evaluation" / "problems" / "redteam" / "generate.py"
    spec = importlib.util.spec_from_file_location("_rt_generate", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_rt_generate"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    summary = json.loads((RES / "summary.json").read_text())
    gen = _generate_module()
    shapes = {
        v.name: dict(shaft=v.shaft, length=v.length, dims=list(v.dims), tip=v.tip,
                     tabs=[dict(center=list(t.center), size=list(t.size)) for t in v.tabs])
        for v in gen.VARIANTS
    }
    baseline = json.loads((RES / "baseline.json").read_text())
    narrative_path = RES / "narrative.json"
    narrative = json.loads(narrative_path.read_text()) if narrative_path.is_file() else {}
    payload = dict(summary, shapes=shapes, baseline=baseline,
                   **{k: v for k, v in narrative.items() if k not in ("findings_html", "limits_html")})
    # Trim fields the page doesn't use.
    for r in payload["e1"] + payload["e2"]:
        r.pop("description", None)
    tpl = (RES / "report_template.html").read_text()
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = tpl.replace("/*__DATA__*/null", blob)
    html = html.replace("<!--__FINDINGS__-->", narrative.get("findings_html", "<p class='muted'>Pending.</p>"))
    html = html.replace("<!--__LIMITS__-->", narrative.get("limits_html", "<p class='muted'>Pending.</p>"))
    out = RES / "report.html"
    out.write_text(html)
    print(f"wrote {out} ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
