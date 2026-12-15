"""Test saved-table plotting without a manifest, workers, or training."""
import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import common
import plot


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fixture(platform, model):
    tags = dict(platform=platform, nodes="4", simulation=str(platform=="A800"), smoke="True", model=model)
    main = []
    for fig, specs in plot.PANELS.items():
        for op, metric, _ in specs:
            main.append(dict(tags, figure=fig, operation=op, scheme="concord", metric=metric,
                             mean_s="1", ci95_high_s="1.2", n="5", status="completed"))
    for op, stages in plot.STAGES.items():
        for metric, _ in stages[:-1]:
            main.append(dict(tags, figure="fig09" if op=="save" else "fig10", operation=op, scheme="concord",
                             metric=metric, mean_s="0.8", ci95_high_s="0.9", n="5", status="completed"))
    piggyback = [dict(tags, operation=op, metric=metric, off_mean_s="2", on_mean_s="1",
                      off_status="completed", on_status="completed")
                 for op, primary in (("save","save_ready_s"), ("hw1","recovery_s"))
                 for metric in (primary,"next_iteration_s")]
    return main, piggyback


class PlotTests(unittest.TestCase):
    def test_breakdown_uses_measured_e2e_and_marks_incomplete_stages(self):
        main = sum((fixture("L20", m)[0] for m in ("10b", "14b", "20b")), [])
        next(r for r in main if r["model"]=="14b" and r["metric"]=="save_net_s")["n"] = "4"
        name, note, panels, _ = list(plot.main_panels(main))[-1]
        self.assertEqual(name, "fig15")
        self.assertIn("14B", note)
        self.assertEqual(len(panels), 2)
        self.assertEqual(panels[0][2][2], ["missing"])
        self.assertEqual(panels[1][2][-1], [(1., 0.)])
        self.assertEqual(plot.measure({"status": "unsupported"}), "N/A")
        self.assertEqual(plot.measure({"status": "completed", "mean_s": "0"}), (0., 0.))

    def test_reject_wrong_platform_and_failed_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, rows = fixture("A800", "2p7b")
            rows[0]["on_status"] = "failed"
            write_table(Path(tmp)/"fig16.csv", rows)
            with self.assertRaises(ValueError):
                plot.read_rows(Path(tmp), "piggyback", "l20")
            panels = next(plot.parity_panels(rows))[2]
            self.assertEqual(panels[0][2][0], [(2., 0.), "missing"])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Optional plotting dependency")
    def test_plot_both_sources_from_outside_checkout(self):
        with tempfile.TemporaryDirectory(prefix="ae plot ") as tmp:
            root = Path(tmp)
            main, piggyback = fixture("A800", "2p7b")
            write_table(root/"main"/"summary.csv", main)
            write_table(root/"piggyback"/"fig16.csv", piggyback)
            saved = {f:f.read_bytes() for f in root.glob("*/*.csv")}
            cmd = [sys.executable, str(common.ROOT/"AE/scripts/plot.py"), "--platform", "a800",
                   "--main-dir", str(root/"main"), "--piggyback-dir", str(root/"piggyback"),
                   "--output-dir", str(root/"out")]
            result = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({f.name for f in (root/"out").iterdir()},
                             {f"fig{i:02}.{ext}" for i in (9,10,11,15,16) for ext in ("png","pdf")})
            self.assertEqual(saved, {f:f.read_bytes() for f in root.glob("*/*.csv")})


if __name__ == "__main__":
    unittest.main()
