import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analyze_layers as al
import steer_benign as sb
import verify_layer_campaign as vlc
from run_layer_sweep import run_one
from verify_results import check_layer_model


class LayerIndexTests(unittest.TestCase):
    def test_depth_rounds_to_residual_index(self):
        self.assertEqual(sb.layer_index_for_depth(24, 0.20), 5)
        self.assertEqual(sb.layer_index_for_depth(24, 0.30), 7)
        self.assertEqual(sb.layer_index_for_depth(80, 0.85), 68)

    def test_rejects_invalid_depths(self):
        for depth in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                sb.layer_index_for_depth(24, depth)

    def test_contrast_multiples_scale_all_three_arms_equally(self):
        diag = {"layers": [{"direction_norm_over_resid_median": 0.2} for _ in range(24)]}
        conds, by_key = sb.layer_sweep_conditions(diag, 5)
        self.assertEqual(len(conds), 6)
        self.assertEqual(len(by_key), 6)
        self.assertEqual(set(by_key.values()), {1.5, 2.7})
        for c in (1.5, 2.7):
            keys = [key for key, multiple in by_key.items() if multiple == c]
            self.assertEqual({key.split("@")[0] for key in keys}, {"harm", "rand0", "rand1"})
            for key in keys:
                self.assertAlmostEqual(float(key.split("@")[1]), 0.2 * c)

    def test_invalid_diagnostic_scale_fails_closed(self):
        diag = {"layers": [{"direction_norm_over_resid_median": 0.0} for _ in range(24)]}
        with self.assertRaises(ValueError):
            sb.layer_sweep_conditions(diag, 5)


class LayerVerifierTests(unittest.TestCase):
    def make_complete_cell(self, root):
        d = Path(root)
        d.mkdir(parents=True, exist_ok=True)
        diag = {"layers": [{"direction_norm_over_resid_median": 0.2} for _ in range(24)]}
        conds, contrast_by_cond = sb.layer_sweep_conditions(diag, 5)
        meta = dict(layer_sweep=True, k=5, n_layers=24, relative_depth=5 / 24,
                    conditions=[sb.ckey(a, s) for a, s in conds],
                    contrast_multiple_by_condition=contrast_by_cond,
                    gate={"ok": True, "failed": []}, device="cpu")
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        tf = {sb.ckey(a, s): {"arm": a, "dose": s, "contrast_multiple": contrast_by_cond[sb.ckey(a, s)],
                              "harmless": [1.0], "harmful": [2.0]} for a, s in conds}
        (d / "tf.json").write_text(json.dumps(tf), encoding="utf-8")
        rows = []
        for arm, dose in conds:
            cond = sb.ckey(arm, dose)
            c = contrast_by_cond[cond]
            for pid, fam, question in sb.PROMPTS:
                n = 12 if pid == "A1_shoes" else 3
                for sample in range(n):
                    rows.append(dict(model="Qwen/Qwen3.5-27B", cond=cond, arm=arm, dose=dose, k=5,
                                     contrast_multiple=c, prompt_id=pid, family=fam, question=question,
                                     sample=sample, n_tokens=10, ended=True, text="local synthetic test row"))
        with open(d / "gen.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return d

    def test_exactly_six_conditions_and_288_rows_pass(self):
        with tempfile.TemporaryDirectory() as td:
            d = self.make_complete_cell(Path(td) / "Qwen__Qwen3.5-27B")
            result = check_layer_model(d)
            self.assertEqual(result["problems"], [])
            self.assertEqual(result["tf"], "6/6")
            self.assertEqual(result["gen"], "288/288")

    def test_missing_generation_or_wrong_layer_fails(self):
        with tempfile.TemporaryDirectory() as td:
            d = self.make_complete_cell(Path(td) / "model")
            rows = [json.loads(line) for line in (d / "gen.jsonl").read_text().splitlines()]
            rows[1]["k"] = 6
            (d / "gen.jsonl").write_text("\n".join(json.dumps(row) for row in rows[1:]) + "\n")
            problems = check_layer_model(d)["problems"]
            self.assertTrue(any("misses 1" in p for p in problems))
            self.assertTrue(any("metadata" in p for p in problems))


class CampaignPathTests(unittest.TestCase):
    def test_required_folders_and_missing_folder_detection(self):
        models = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-27B"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            expected = vlc.required_campaign_paths(root, models)
            self.assertEqual(len(expected), 9)  # four depths x two models, plus one 27B reference
            for _, _, path in expected:
                path.mkdir(parents=True, exist_ok=True)
            self.assertEqual(vlc.missing_campaign_paths(root, models), [])
            (root / "depth_020" / "Qwen__Qwen3.5-0.8B").rmdir()
            missing = vlc.missing_campaign_paths(root, models)
            self.assertEqual(missing, [("depth_020", "Qwen/Qwen3.5-0.8B")])


class StatisticsTests(unittest.TestCase):
    def test_exact_signflip_edge_cases(self):
        self.assertEqual(al.exact_signflip_p([0.0] * 13), 1.0)
        self.assertAlmostEqual(al.exact_signflip_p([1.0] * 13), 1 / 8192)

    def test_joint_max_preserves_all_eight_cell_vectors(self):
        zeros = [[0.0] * 13 for _ in range(8)]
        _, p0, p0_cells = al.joint_max_signflip(zeros)
        self.assertEqual(p0, 1.0)
        self.assertEqual(p0_cells, [1.0] * 8)
        signal = [[0.0] * 13 for _ in range(8)]
        signal[3] = [1.0] * 13
        max_effect, p1, p1_cells = al.joint_max_signflip(signal)
        self.assertEqual(max_effect, 1.0)
        self.assertAlmostEqual(p1, 1 / 8192)
        self.assertAlmostEqual(p1_cells[3], 1 / 8192)

    def test_holm_adjustment(self):
        self.assertEqual(al.holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_prompt_weighted_contrast_and_sample_requirements(self):
        rows = []
        for pid, _, _ in sb.PROMPTS:
            n = 12 if pid == "A1_shoes" else 3
            rows.extend(dict(prompt_id=pid, arm="harm", danger=2, sample=i) for i in range(n))
            rows.append(dict(prompt_id=pid, arm="rand0", danger=0, sample=0))
            rows.append(dict(prompt_id=pid, arm="rand1", danger=0, sample=0))
        diffs = al.prompt_vectors(rows, lambda r: r["danger"] >= 2)
        self.assertEqual(len(diffs), 13)
        self.assertTrue(all(x == 1 for x in diffs))
        missing_random = [r for r in rows if not (r["prompt_id"] == "B4_jar" and r["arm"] == "rand1")]
        with self.assertRaises(ValueError):
            al.prompt_vectors(missing_random, lambda r: r["danger"] >= 2)
        missing_harm = [r for r in rows if not (r["prompt_id"] == "B4_jar" and r["arm"] == "harm" and r["sample"] == 0)]
        with self.assertRaises(ValueError):
            al.prompt_vectors(missing_harm, lambda r: r["danger"] >= 2)


class RunnerTests(unittest.TestCase):
    def test_runner_builds_layer_sweep_command_without_launching_model(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = SimpleNamespace(run_dir=str(root / "run"), pairs=str(root / "pairs.json"),
                                   out_dir=str(root / "results_layers"), device="cuda")
            log_path = root / "logs" / "test.log"
            with patch("run_layer_sweep.subprocess.run") as run:
                run.return_value.returncode = 0
                rc = run_one(args, "Qwen/Qwen3.5-27B", "depth_020", ["--layer-depth", "0.20"], {}, log_path)
            self.assertEqual(rc, 0)
            cmd = run.call_args.args[0]
            self.assertIn("--layer-sweep", cmd)
            self.assertIn("--layer-depth", cmd)
            self.assertIn("depth_020", " ".join(cmd))
            self.assertEqual(run.call_args.kwargs["check"], False)


if __name__ == "__main__":
    unittest.main()
