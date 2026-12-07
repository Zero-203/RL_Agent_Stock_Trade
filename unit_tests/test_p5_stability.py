import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_p5_stability as study
from ensemble.selection import ALGORITHMS, SEEDS
from ensemble.stability import grid, held_out_seeds, select_robust, summarize


class StabilityStudy(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(algorithm=a, seed=s, sharpe=v, model_sha256=f"{a}-{s}",
                 split="validation", threshold_mode="none")
            for a in ALGORITHMS for s, v in zip(SEEDS, (-3., -1., -2.))
        ]

    def test_sample_sd_and_tied_algorithms_are_order_independent(self):
        first = summarize(grid(self.rows))[0]
        self.assertEqual((first["mean"], first["sd"], first["robust_score"]), (-2, 1, -3))
        result = select_robust(self.rows[::-1])
        self.assertEqual((result["algorithm"], result["seed"]), ("ppo", 2026))

    def test_penalty_can_change_winner_and_tied_median_uses_first_seed(self):
        for row in self.rows[-3:]:
            row["sharpe"] = -2.5
        result = select_robust(self.rows)
        self.assertEqual((result["algorithm"], result["seed"]), ("tqc", 42))

    def test_held_seed_cannot_influence_its_own_selection(self):
        def fold():
            return [r["algorithm"] for r in held_out_seeds(grid(self.rows)) if r["held_seed"] == 2026]
        self.assertEqual(fold(), ["ppo"] * 3)
        self.rows[-1]["sharpe"] = 999
        self.assertEqual(fold(), ["ppo"] * 3)

    def test_invalid_grids_and_test_data_are_rejected(self):
        for changes in (dict(split="test"), dict(threshold_mode="simple"), dict(sharpe=float("nan"))):
            with self.assertRaises(ValueError):
                select_robust([{**self.rows[0], **changes}, *self.rows[1:]])
        for candidates in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                select_robust(candidates)

    def test_replay_identity_must_match(self):
        bad = dict(self.rows[0], mode="none", model_sha256="wrong")
        with self.assertRaisesRegex(ValueError, "identity"):
            study.replay_rows(dict(split="validation", replay_runs=[bad]), self.rows)

    def test_cannot_overwrite_existing_record(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileExistsError):
                study.run(ROOT, Path(temp))
