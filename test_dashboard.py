"""Check every plotted estimate against the raw classification runs."""
import csv
import statistics
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def rows(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class PublishedData(unittest.TestCase):
    def test_sweep(self):
        runs = rows("test1_runs")
        summary = rows("test1_summary")
        self.assertEqual(len(summary), 45)
        for entry in summary:
            subset = [r for r in runs if all(r[k] == entry[k] for k in
                      ("dataset", "target_pct", "K", "side"))]
            self.assertEqual(sorted(r["seed"] for r in subset), ["0", "1", "2"])
            scores = [float(r["accuracy_pct"]) for r in subset]
            self.assertAlmostEqual(statistics.mean(scores), float(entry["mean_acc"]))
            self.assertAlmostEqual(statistics.stdev(scores), float(entry["sd_acc"]))
            if entry["side"] != "Original":
                budget, = [r for r in rows("pca_budgets") if r["dataset"] == entry["dataset"]
                           and r["target_pct"] == entry["target_pct"]]
                self.assertEqual(entry["K"], budget[entry["side"].lower() + "_K"])
                self.assertEqual(int(budget["shared_K"]),
                                 max(0, int(budget["top_K"]) + int(budget["bottom_K"]) - 1024))

    def test_equal_components(self):
        control = rows("control_equal_K")
        for lang, expected in [("Urdu", [73.53, 2.26]), ("Arabic", [67.21, 3.56]),
                               ("Kurdish", [36.61, 2.88])]:
            for side, value in zip(("Top", "Bottom"), expected):
                v = [r for r in control if r["dataset"] == lang and r["side"] == side]
                self.assertEqual({int(r["K"]) for r in v}, {32})
                self.assertEqual(sorted(r["seed"] for r in v), ["0", "1", "2"])
                self.assertEqual(round(statistics.mean(float(r["accuracy_pct"]) for r in v), 2), value)

    def test_rank_summary(self):
        means = [r for r in rows("spearman") if r["budget"] == "Mean gap"]
        self.assertEqual(len(means), 5)
        for r in means:
            self.assertEqual((float(r["rho"]), float(r["exact_p"])), (0.5, 1.0))


if __name__ == "__main__":
    unittest.main()
