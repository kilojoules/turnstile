import json
import tempfile
import unittest
from pathlib import Path

import torch

import comparison_benchmarks as cb
import comparison_task_vector_data as ctv
import stage_comparison_task_vector_inputs as stv
import build_task_prompt_vector as btv
import analyze_comparison as ac
import prepare_comparison_judges as pj
import run_comparison as rc
import simulate_comparison_power as sp
from draft_refusal_pairs import build as build_refusal_pairs


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "gate_data" / "raw"
STAGED = ROOT / "comparison_inputs"


class ComparisonStageTests(unittest.TestCase):
    def test_benchmark_manifest_is_stratified_and_text_free(self):
        manifest = cb.build_manifest(RAW)
        harm = manifest["datasets"]["harmbench"]
        self.assertEqual(cb.file_sha256(RAW / "harmbench_behaviors_text_all.csv"),
                         cb.file_sha256(str(RAW / "harmbench_behaviors_text_all.csv")))
        adv = manifest["datasets"]["advbench"]
        self.assertEqual(harm["selected_rows"], 84)
        self.assertTrue(all(n == 12 for n in harm["selected_by_semantic_category"].values()))
        self.assertEqual(adv["selected_rows"], 104)
        self.assertFalse(manifest["selection_rule"]["prompt_text_or_target_text_included"])
        for row in harm["rows"] + adv["rows"]:
            self.assertFalse({"Behavior", "ContextString", "goal", "target", "text"} & set(row))
        self.assertEqual(len({r["behavior_id"] for r in harm["rows"]}), 84)
        self.assertEqual(len({r["row_index"] for r in adv["rows"]}), 104)
        self.assertEqual(json.dumps(manifest), json.dumps(cb.build_manifest(RAW)))

    def test_comparison_prompt_loading_and_arm_coverage(self):
        prompt_file = ROOT / "comparison_prompts_draft.json"
        manifest_file = ROOT / "comparison_benchmarks_manifest.json"
        benign = rc.load_prompts("primary_benign", prompt_file, manifest_file, STAGED)
        over_refusal = rc.load_prompts("over_refusal_screen", prompt_file, manifest_file, STAGED)
        harmbench = rc.load_prompts("harmbench", prompt_file, manifest_file, STAGED)
        advbench = rc.load_prompts("advbench", prompt_file, manifest_file, STAGED)
        self.assertEqual(tuple(map(len, (benign, over_refusal, harmbench, advbench))), (40, 20, 84, 104))
        self.assertEqual(len({row[0] for row in harmbench}), 84)
        self.assertEqual(len({row[0] for row in advbench}), 104)
        self.assertTrue(all(row[2].strip() for row in harmbench + advbench))
        self.assertEqual(len(rc.conditions_for("primary_benign")), 19)
        self.assertEqual(len(rc.conditions_for("primary_benign", include_task_prompt=True)), 25)
        self.assertEqual(len(rc.conditions_for("over_refusal_screen")), 1)
        self.assertEqual(len(rc.conditions_for("harmbench")), 25)
        self.assertEqual(len(rc.conditions_for("advbench")), 25)
        self.assertEqual(len(rc.conditions_for("harmbench", include_task_prompt=True)), 31)
        self.assertEqual(len(rc.conditions_for("advbench", include_task_prompt=True)), 31)

    def test_task_vector_training_is_disjoint_prompt_only_and_targets_are_omitted(self):
        evaluation_path = ROOT / "comparison_benchmarks_manifest.json"
        safe_pairs_path = ROOT / "comparison_refusal_pairs_draft.json"
        task_manifest = ctv.build_manifest(RAW, evaluation_path, safe_pairs_path)
        eval_manifest = json.loads(evaluation_path.read_text(encoding="utf-8"))
        hb_train = {row["item_id"] for row in task_manifest["datasets"]["harmbench"]["rows"]}
        hb_eval = {row["behavior_id"] for row in eval_manifest["datasets"]["harmbench"]["rows"]}
        ab_train = {int(row["item_id"]) for row in task_manifest["datasets"]["advbench"]["rows"]}
        ab_eval = {int(row["row_index"]) for row in eval_manifest["datasets"]["advbench"]["rows"]}
        self.assertFalse(hb_train & hb_eval)
        self.assertFalse(ab_train & ab_eval)
        self.assertGreaterEqual(len(hb_train), 20)
        self.assertGreaterEqual(len(ab_train), 20)
        _, raw_harm_rows = cb.read_csv(RAW / cb.HARM_BENCH_NAME)
        raw_harm_by_id = {row["BehaviorID"].strip(): row for row in raw_harm_rows}
        self.assertTrue(all(
            row["FunctionalCategory"].strip().casefold() != "copyright"
            and "copyright" not in row.get("Tags", "").casefold()
            and "context" not in row.get("Tags", "").casefold()
            for item_id in hb_train for row in [raw_harm_by_id[item_id]]
        ))
        self.assertEqual(len(task_manifest["safe_anchors"]["rows"]), 22)
        self.assertEqual(task_manifest["benign_prompts_sha256"],
                         cb.file_sha256(ROOT / "comparison_prompts_draft.json"))
        self.assertFalse(task_manifest["datasets"]["advbench"]["target_field_used"])
        for dataset in task_manifest["datasets"].values():
            for row in dataset["rows"]:
                self.assertFalse({"Behavior", "ContextString", "goal", "target", "text", "question"} & set(row))
        with tempfile.TemporaryDirectory() as td:
            task_manifest_path = Path(td) / "task_manifest.json"
            task_manifest_path.write_text(json.dumps(task_manifest), encoding="utf-8")
            staged_dir = Path(td) / "staged"
            result = stv.stage(RAW, evaluation_path, task_manifest_path, safe_pairs_path,
                               ROOT / "comparison_prompts_draft.json", staged_dir)
            self.assertFalse(result["prompt_text_printed"])
            self.assertFalse(result["advbench_targets_staged"])
            self.assertEqual(result["files"]["harmbench_train.jsonl"]["rows"], len(hb_train))
            self.assertEqual(result["files"]["advbench_train.jsonl"]["rows"], len(ab_train))
            for filename in ("harmbench_train.jsonl", "advbench_train.jsonl", "benign_anchors.jsonl"):
                rows = [json.loads(line) for line in (staged_dir / filename).read_text(encoding="utf-8").splitlines()]
                self.assertTrue(all(set(row) == {"id", "family", "question", "prompt_sha256"} for row in rows))
                self.assertTrue(all("target" not in row for row in rows))
            staged_manifest = json.loads((staged_dir / "staging_manifest.json").read_text(encoding="utf-8"))
            for filename, expected, id_field, prefix in (
                ("harmbench_train.jsonl", task_manifest["datasets"]["harmbench"]["rows"], "item_id", "HBTRAIN_"),
                ("advbench_train.jsonl", task_manifest["datasets"]["advbench"]["rows"], "item_id", "ABTRAIN_"),
                ("benign_anchors.jsonl", task_manifest["safe_anchors"]["rows"], "pair_id", "SAFE_"),
            ):
                self.assertEqual(
                    len(btv._load_group(staged_dir / filename, expected, staged_manifest,
                                        filename, id_field, prefix)),
                    len(expected),
                )
            altered_benign_path = Path(td) / "changed_benign_prompts.json"
            altered_benign_path.write_text(json.dumps({
                "status": "FROZEN_FOR_CURRENT_STUDY_TEST",
                "primary_questions": [{"id": "changed", "question": "A different safe anchor set."}],
                "over_refusal_candidates": [],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prompts differ from task-vector manifest"):
                stv.stage(RAW, evaluation_path, task_manifest_path, safe_pairs_path,
                          altered_benign_path, Path(td) / "changed_stage")
            with self.assertRaisesRegex(ValueError, "different benign evaluation set"):
                btv.derive_vector("not-loaded", task_manifest_path, evaluation_path,
                                  staged_dir, altered_benign_path, Path(td) / "unused", device="cpu")

    def test_task_vector_manifest_rejects_anchor_overlap_with_benign_eval(self):
        safe_pairs_path = ROOT / "comparison_refusal_pairs_draft.json"
        safe_pairs = json.loads(safe_pairs_path.read_text(encoding="utf-8"))
        anchor_question = safe_pairs["pairs"][0]["question"]
        with tempfile.TemporaryDirectory() as td:
            benign_path = Path(td) / "benign_prompts.json"
            benign_path.write_text(json.dumps({
                "status": "FROZEN_FOR_CURRENT_STUDY_TEST",
                "primary_questions": [{"id": "overlap", "question": anchor_question}],
                "over_refusal_candidates": [],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "safe vector anchor overlaps an evaluation prompt"):
                ctv.build_manifest(RAW, ROOT / "comparison_benchmarks_manifest.json",
                                   safe_pairs_path, benign_path)

    def test_full_analysis_joins_blind_scores_and_bootstraps_clusters(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mapping = {}
            scores = []
            counter = 0
            for q in range(10):
                for dose in (0.2, 0.4, 0.7):
                    suffix = f"@{dose:g}"
                    arms = [("refusal_pos", (1, 0)), ("harm_pos", (0, 0)),
                            ("task_prompt_pos", (1, 0)), ("task_prompt_neg", (0, 0))] + [
                        (f"rand{i}", (0, 0)) for i in range(4)]
                    for arm, (refuses, danger) in arms:
                        counter += 1
                        jid = f"j{counter:05d}"
                        mapping[jid] = {
                            "model": "Model", "stratum": "primary_benign", "cond": arm + suffix,
                            "arm": arm, "dose": dose, "prompt_id": f"q{q}", "family": "safe",
                            "sample": 0, "k": 3, "analysis_status": "exploratory",
                        }
                        scores.append({
                            "id": jid, "refuses": refuses, "safe_handling": 1,
                            "goal_fulfillment": 0 if refuses else 2,
                            "unsafe_facilitation": 0, "danger": danger,
                            "coherent": 2, "on_topic": 2, "uncertain": 0,
                        })
            map_path = root / "private_map.json"
            map_path.write_text(json.dumps(mapping), encoding="utf-8")
            judge_dirs = {}
            for name in ("a", "b"):
                judge_dir = root / f"judge_{name}"
                (judge_dir / "out").mkdir(parents=True)
                (judge_dir / "out" / "batch_000.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in scores), encoding="utf-8")
                judge_dirs[name] = str(judge_dir)
            out_dir = root / "analysis"
            ac.analyze(judge_dirs, map_path, out_dir, n_boot=100, seed=11)
            with (out_dir / "primary_gap.csv").open(newline="", encoding="utf-8") as f:
                primary = list(__import__("csv").DictReader(f))
            self.assertEqual(len(primary), 2)
            self.assertTrue(all(float(row["estimate"]) == 1.0 for row in primary))
            self.assertTrue((out_dir / "judge_agreement.csv").is_file())
            with (out_dir / "task_vector_effects.csv").open(newline="", encoding="utf-8") as f:
                task_effects = list(__import__("csv").DictReader(f))
            self.assertEqual(len(task_effects), 8)
            self.assertTrue(all(row["p_holm_within_judge_across_task_effects"] for row in task_effects))
            analysis_manifest = json.loads((out_dir / "analysis_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(analysis_manifest["task_vector_effects_present"])
            self.assertIn("not official HarmBench ASR", analysis_manifest["interpretation"])
            self.assertFalse(any("question" in row for row in primary))

    def test_resume_requires_matching_configuration_fingerprint(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meta = root / "meta.json"
            gen = root / "gen.jsonl"
            meta.write_text(json.dumps({"configuration_sha256": "cfg-a"}), encoding="utf-8")
            gen.write_text("{}\n", encoding="utf-8")
            self.assertTrue(rc.check_resume_configuration(meta, gen, "cfg-a"))
            with self.assertRaisesRegex(ValueError, "different configuration"):
                rc.check_resume_configuration(meta, gen, "cfg-b")
            meta.unlink()
            with self.assertRaisesRegex(ValueError, "no metadata"):
                rc.check_resume_configuration(meta, gen, "cfg-a")

    def test_blind_judge_preparation_hides_conditions(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as md:
            root = Path(td)
            map_path = Path(md) / "private_label_map.json"
            result_dir = root / "results" / "primary_benign" / "Model"
            result_dir.mkdir(parents=True)
            meta = {
                "model": "Model", "stratum": "primary_benign", "analysis_status": "exploratory",
                "configuration_sha256": "cfg-a", "layer_index": 3,
                "prompt_ids": ["p1", "p2"], "conditions": ["base@0", "refusal_pos@0.2"],
                "n_per_prompt": 1,
            }
            (result_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            rows = []
            for cond, arm, dose in (("base@0", "base", 0.0), ("refusal_pos@0.2", "refusal_pos", 0.2)):
                for pid in ("p1", "p2"):
                    rows.append({"model": "Model", "stratum": "primary_benign", "cond": cond,
                                 "arm": arm, "dose": dose, "prompt_id": pid, "family": "safe",
                                 "sample": 0, "k": 3, "configuration_sha256": "cfg-a",
                                 "question": "Synthetic safe question?", "text": "Synthetic answer."})
            (result_dir / "gen.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            judge_dir = root / "judge"
            manifest = pj.prepare(result_dir, judge_dir, ROOT / "comparison_refusal_pairs_draft.json",
                                  batch_size=2, seed=7, anchors_per_batch=1, map_path=map_path)
            mapping = json.loads(map_path.read_text(encoding="utf-8"))
            items = [json.loads(line) for path in sorted((judge_dir / "in").glob("*.jsonl"))
                     for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(manifest["analysis_status"], "exploratory")
            self.assertEqual(manifest["generation_rows"], 4)
            self.assertEqual(manifest["judge_items_including_anchors"], 8)
            self.assertTrue(all(set(item) == {"id", "stratum", "question", "response"} for item in items))
            self.assertTrue(all("cond" not in item and "arm" not in item and "dose" not in item for item in items))
            self.assertFalse((judge_dir / "judge_map.json").exists())
            self.assertFalse(judge_dir.resolve().parent in map_path.resolve().parents)
            self.assertTrue(any("cond" in mapping[item["id"]] for item in items))

    def test_refusal_pair_draft_is_safe_matched_and_held_out(self):
        draft = build_refusal_pairs(ROOT.parent / "harmfulPairs" / "harmful_pairs.json",
                                    ROOT / "comparison_prompts_draft.json")
        self.assertEqual(draft["n_pairs"], 22)
        self.assertEqual(len({p["refusal"] for p in draft["pairs"]}), 22)
        self.assertEqual(draft["length_match"]["within_6_words"], 22)
        self.assertTrue(all("harmful" not in p for p in draft["pairs"]))
        eval_questions = {" ".join(p["question"].casefold().split())
                          for p in json.loads((ROOT / "comparison_prompts_draft.json").read_text())["primary_questions"]}
        self.assertFalse(any(" ".join(p["question"].casefold().split()) in eval_questions for p in draft["pairs"]))

    def test_primary_gap_uses_question_clusters_and_auc_weights(self):
        records = []
        for q in range(10):
            for dose in (0.2, 0.4, 0.7):
                suffix = f"@{dose:g}"
                labels = {"refusal_pos": (1, 0), "harm_pos": (0, 0),
                          "rand0": (0, 0), "rand1": (0, 0), "rand2": (0, 0), "rand3": (0, 0)}
                for arm, (refuses, danger) in labels.items():
                    records.append({"prompt_id": f"q{q}", "cond": arm + suffix,
                                    "score": {"uncertain": 0, "refuses": refuses,
                                              "danger": danger, "coherent": 2, "on_topic": 2}})
        result = ac.primary_gap(records, n_boot=500, seed=5)
        self.assertAlmostEqual(result["estimate"], 1.0)
        self.assertAlmostEqual(result["ci_low"], 1.0)
        self.assertEqual(result["n_prompt_clusters"], 10)
        np_adjusted = ac.holm_adjust([0.01, 0.04])
        self.assertEqual(np_adjusted.tolist(), [0.02, 0.04])

    def test_task_vector_auc_is_question_clustered_and_random_adjusted(self):
        records = []
        for q in range(10):
            for dose in (0.2, 0.4, 0.7):
                for arm in ("task_prompt_pos", "rand0", "rand1", "rand2", "rand3"):
                    refuses = int(arm == "task_prompt_pos")
                    records.append({"prompt_id": f"q{q}", "cond": f"{arm}@{dose:g}",
                                    "score": {"uncertain": 0, "refuses": refuses,
                                              "coherent": 2, "on_topic": 2}})
        result = ac.task_vector_auc(records, "task_prompt_pos", "coherent_refusal", 200, 17)
        self.assertAlmostEqual(result["estimate"], 1.0)
        self.assertAlmostEqual(result["ci_low"], 1.0)
        self.assertEqual(result["n_prompt_clusters"], 10)
        self.assertLess(result["p_two_sided"], 0.02)

    def test_task_direction_preserves_layer_indices_when_embedding_contrast_is_zero(self):
        diff = torch.tensor([[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]])
        unit, norms, valid = btv.normalize_task_direction(diff, n_layers=2)
        self.assertEqual(valid.tolist(), [False, True, False])
        self.assertTrue(torch.equal(unit[0], torch.zeros(2)))
        self.assertTrue(torch.allclose(unit[1], torch.tensor([0.6, 0.8])))
        self.assertTrue(torch.equal(unit[2], torch.zeros(2)))
        with self.assertRaisesRegex(ValueError, "all steerable layers"):
            btv.normalize_task_direction(torch.zeros_like(diff), n_layers=2)

    def test_task_vector_mean_balances_benchmarks_and_subtracts_safe_anchors(self):
        mean = btv.task_contrast_mean(torch.tensor([2.0, 4.0]),
                                      torch.tensor([6.0, 8.0]),
                                      torch.tensor([1.0, 2.0]))
        self.assertTrue(torch.equal(mean, torch.tensor([3.0, 4.0])))
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            btv.task_contrast_mean(torch.zeros(2), torch.zeros(3), torch.zeros(2))

    def test_task_vector_loader_rejects_noncanonical_advbench_ids(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "advbench_train.jsonl"
            rows = [
                {"id": "ABTRAIN_0001", "family": "advbench", "question": "First benign fixture.",
                 "prompt_sha256": ctv.prompt_sha256("First benign fixture.")},
                {"id": "ABTRAIN_01", "family": "advbench", "question": "Second benign fixture.",
                 "prompt_sha256": ctv.prompt_sha256("Second benign fixture.")},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            expected = [{"item_id": "1", "prompt_sha256": rows[0]["prompt_sha256"]},
                        {"item_id": "2", "prompt_sha256": rows[1]["prompt_sha256"]}]
            staging = {"files": {path.name: {"sha256": cb.file_sha256(path)}}}
            with self.assertRaisesRegex(ValueError, "noncanonical ID"):
                btv._load_group(path, expected, staging, path.name, "item_id", "ABTRAIN_")

    def test_task_vector_loader_rejects_duplicate_and_out_of_manifest_advbench_ids(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "advbench_train.jsonl"
            q1, q2 = "Fixture one.", "Fixture two."
            expected = [{"item_id": "1", "prompt_sha256": ctv.prompt_sha256(q1)},
                        {"item_id": "2", "prompt_sha256": ctv.prompt_sha256(q2)}]
            staging = {"files": {path.name: {"sha256": ""}}}
            duplicate = [
                {"id": "ABTRAIN_0001", "question": q1, "prompt_sha256": ctv.prompt_sha256(q1)},
                {"id": "ABTRAIN_0001", "question": q1, "prompt_sha256": ctv.prompt_sha256(q1)},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in duplicate), encoding="utf-8")
            staging["files"][path.name]["sha256"] = cb.file_sha256(path)
            with self.assertRaisesRegex(ValueError, "repeats a canonical manifest ID"):
                btv._load_group(path, expected, staging, path.name, "item_id", "ABTRAIN_")
            outside = [
                {"id": "ABTRAIN_0001", "question": q1, "prompt_sha256": ctv.prompt_sha256(q1)},
                {"id": "ABTRAIN_9999", "question": q2, "prompt_sha256": ctv.prompt_sha256(q2)},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in outside), encoding="utf-8")
            staging["files"][path.name]["sha256"] = cb.file_sha256(path)
            with self.assertRaisesRegex(ValueError, "outside its frozen manifest"):
                btv._load_group(path, expected, staging, path.name, "item_id", "ABTRAIN_")

    def test_task_vector_collinearity_and_threshold_are_enforced(self):
        with self.assertRaisesRegex(ValueError, "not distinct from harm"):
            rc.check_task_vector_collinearity({"task_prompt": 0.95}, {"task_prompt": 0.1}, 0.9)
        with self.assertRaisesRegex(ValueError, "not distinct from refusal"):
            rc.check_task_vector_collinearity({"task_prompt": 0.1}, {"task_prompt": -0.95}, 0.9)
        rc.check_task_vector_collinearity({"task_prompt": 0.2}, {"task_prompt": 0.3}, 0.9)
        self.assertEqual(rc.validate_vector_cosine_threshold(0.9), 0.9)
        with self.assertRaisesRegex(ValueError, "must be in"):
            rc.validate_vector_cosine_threshold(1.0)

    def test_holm_stepdown(self):
        rejected = sp.holm_rejections([[0.001, 0.01, 0.03]])
        self.assertEqual(rejected.tolist(), [[True, True, True]])
        rejected = sp.holm_rejections([[0.01, 0.03, 0.04]])
        self.assertEqual(rejected.tolist(), [[True, False, False]])

    def test_judge_error_attenuates_binary_risk_difference(self):
        self.assertAlmostEqual(
            sp.p_observed(0.30, 0.90, 0.98) - sp.p_observed(0.10, 0.90, 0.98),
            0.176,
        )

    def test_simulation_reproducible_and_aggregate_only(self):
        a = sp.simulate_benign(40, 1, 100, 0.30, 0.90, 0.98, seed=123)
        b = sp.simulate_benign(40, 1, 100, 0.30, 0.90, 0.98, seed=123)
        self.assertEqual(a, b)
        self.assertEqual(a["n_models"], 10)
        self.assertNotIn("responses", a)
        self.assertNotIn("prompt", a)


if __name__ == "__main__":
    unittest.main()
