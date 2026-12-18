"""Test saved-table plotting without a manifest, workers, or training."""
import csv
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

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


def scale_fixture():
    return [dict(platform="L20", figure="fig12", model="14b", simulation="False", smoke="True",
                 scheme=scheme, nodes=str(n), operation=op, metric=metric, status="completed",
                 mean_s=str((i+1)*10/n + j))
            for i, scheme in enumerate(plot.SCHEMES) for n in (16, 4, 8)
            for j, (op, metric) in enumerate([("save", "save_ready_s"), ("sw", "recovery_s"),
                                              ("hw1", "recovery_s"), ("save", "iteration_with_save_s")])]


class PlotTests(unittest.TestCase):
    def test_coding_panels_share_k2_m2_and_match_intervals_by_layout(self):
        tags = dict(platform="L20", nodes="8", simulation="False", smoke="False", model="14b")
        rows = [dict(tags, coding_k=k, coding_m=m, save_status="completed", save_s=10*k+m,
                     sw_status="failed", hw1_status="missing") for k, m in common.FIG13_LAYOUTS]
        summaries = [dict(tags, coding_k=k, coding_m=m, scheme="concord", operation="save",
                          metric="save_ready_s", status="completed", mean_s=10*k+m,
                          ci95_high_s=10*k+m+.25) for k, m in reversed(common.FIG13_LAYOUTS)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_table(path/"fig13.csv", rows)
            write_table(path/"summary.csv", summaries)
            _, (left, right), _ = plot.line_panels(plot.read_rows(path, "coding"), "coding")
            self.assertEqual(left[2][0], [(22, .25), (42, .25), (62, .25)])
            self.assertEqual(right[2][0], [(22, .25), (23, .25), (24, .25)])
            self.assertTrue(math.isnan(right[2][1][0][0]))
            summaries[0]["mean_s"] = 99
            write_table(path/"summary.csv", summaries)
            with self.assertRaisesRegex(ValueError, "Mean differs"):
                plot.read_rows(path, "coding")

    def test_piggyback_intervals_do_not_mix_modes_or_operations(self):
        _, rows = fixture("A800", "2p7b")
        summary = [dict(row, scheme="concord", status="completed", async_parity=mode,
                        mean_s=row[mode+"_mean_s"],
                        ci95_high_s=float(row[mode+"_mean_s"])+(.5 if mode=="on" else .25))
                   for row in rows if row["operation"] == "save" for mode in ("on", "off")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_table(path/"fig16.csv", rows)
            write_table(path/"summary.csv", summary)
            panels = next(plot.parity_panels(plot.read_rows(path, "piggyback")))[2]
            self.assertEqual(panels[0][2][0], [(2., .25), (1., .5)])
            self.assertEqual(panels[2][2][0], [(2., 0.), (1., 0.)])

    def test_scale_intervals_follow_node_order_and_missing_data(self):
        rows = scale_fixture()
        rows[0]["status"] = "failed"
        for row in rows:
            row["ci95_high_s"] = str(float(row["mean_s"])+.125)
        _, panels, _ = plot.line_panels(rows, "scale")
        curve = panels[0][2][0]
        self.assertEqual(curve[:2], [(2.5, .125), (1.25, .125)])
        self.assertTrue(math.isnan(curve[2][0]))

    def test_scale_panels_only_include_requested_sizes(self):
        for sizes in [(8,), (4, 8), (4, 8, 16)]:
            rows = [r for r in scale_fixture() if int(r["nodes"]) in sizes]
            name, panels, series = plot.line_panels(rows, "scale")
            self.assertEqual(name, "fig12")
            self.assertEqual(len(series), 5)
            self.assertEqual(len(panels), 3)
            for _, ticks, curves in panels:
                self.assertEqual(ticks, sizes)
                self.assertTrue(all(len(c) == len(sizes) for c in curves))

    def test_l20_coding_still_works_without_scale(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(plot, "ROOT", Path(tmp)), \
                patch.object(sys, "argv", ["plot.py", "--platform", "l20"]), patch.object(plot, "render") as render:
            run = Path(tmp)/"AE/results/l20-fig13"
            rows = [dict(platform="L20", nodes="8", simulation="False", smoke="False",
                         model="14b", coding_k="2", coding_m="2")]
            write_table(run/"fig13.csv", rows)
            plot.main()
            render.assert_called_once_with(rows, "coding", run/"figures")

    def test_scale_selects_means_and_preserves_missing_points(self):
        rows = scale_fixture()
        points = plot.scale_points(rows)
        self.assertEqual(len(points), 45)
        self.assertEqual(points["save", "gemini2", 16], 10/16)
        self.assertEqual(points["sw", "concord", 4], 13.5)
        self.assertEqual(points["hw1", "concord", 4], 14.5)
        rows[0].update(status="failed", mean_s="")
        self.assertTrue(math.isnan(plot.scale_points(rows)["save", "gemini2", 16]))
        with self.assertRaises(ValueError):
            plot.scale_points(rows + rows[:1])
        with self.assertRaises(ValueError):
            plot.scale_points([dict(rows[1], mean_s="inf")])

    def test_scale_rejects_mixed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = scale_fixture()
            for field, value in [("platform", "A800"), ("simulation", "True"), ("nodes", "6"),
                                 ("model", "20b"), ("figure", "fig09"), ("smoke", "False")]:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    write_table(root/"summary.csv", rows[:-1] + [dict(rows[-1], **{field: value})])
                    plot.read_rows(root, "scale", "l20")

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Optional plotting dependency")
    def test_l20_default_renders_both_from_csv(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(plot, "ROOT", Path(tmp)), \
                patch.object(sys, "argv", ["plot.py", "--platform", "l20"]):
            root = Path(tmp)/"AE/results"
            scale, coding = root/"l20-scale", root/"l20-fig13"
            write_table(scale/"summary.csv", scale_fixture())
            write_table(coding/"fig13.csv", [
                dict(platform="L20", nodes="8", simulation="False", smoke="True", model="14b",
                     coding_k=k, coding_m=m, save_status="completed", save_s=k,
                     sw_status="completed", sw_s=m, hw1_status="completed", hw1_s=k+m)
                for k, m in common.FIG13_LAYOUTS])
            plot.main()
            for run, fig in [(scale, "fig12"), (coding, "fig13")]:
                for ext in (".png", ".pdf"):
                    self.assertGreater((run/"figures"/(fig+ext)).stat().st_size, 1000)

    def test_only_scale_with_custom_directories(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(plot, "render") as render:
            root = Path(tmp)
            rows = scale_fixture()
            write_table(root/"summary.csv", rows)
            with patch.object(sys, "argv", ["plot.py", "--platform", "l20", "--only", "scale",
                                           "--scale-dir", tmp, "--output-dir", str(root/"out")]):
                plot.main()
            render.assert_called_once_with(rows, "scale", root/"out")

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
