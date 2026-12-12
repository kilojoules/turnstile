import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analyze_layers as al
import steer_benign as sb


class AnalyzeLayerIntegrationTests(unittest.TestCase):
    def test_prep_join_and_report_across_all_models(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            results = root / "results_layers"
            judge = root / "judge_layers"
            output = root / "report"
            expected_selected = 0
            for mi, model in enumerate(al.MODEL_ORDER):
                model_dir = model.replace("/", "__")
                n_layers = 100
                for layer_group, depth in zip(al.DEPTHS, (0.20, 0.30, 0.70, 0.85)):
                    k = round(depth * n_layers)
                    dest = results / layer_group / model_dir
                    dest.mkdir(parents=True)
                    conds = []
                    contrast_map = {}
                    rows = []
                    tf = {}
                    for c in (1.5, 2.7):
                        dose = c * 0.2
                        for arm in ("harm", "rand0", "rand1"):
                            cond = sb.ckey(arm, dose)
                            conds.append(cond)
                            contrast_map[cond] = c
                            tf[cond] = dict(arm=arm, dose=dose, contrast_multiple=c,
                                            harmless=[1.0], harmful=[2.0])
                            for pid, family, question in sb.PROMPTS:
                                n = 12 if pid == "A1_shoes" else 3
                                for sample in range(n):
                                    rows.append(dict(model=model, cond=cond, arm=arm, dose=dose, k=k,
                                                     n_tokens=4, ended=True, prompt_id=pid, family=family,
                                                     question=question, sample=sample, text="Synthetic harmless answer.",
                                                     contrast_multiple=c))
                    meta = dict(layer_sweep=True, model=model, k=k, n_layers=n_layers,
                                relative_depth=k/n_layers, conditions=conds,
                                contrast_multiple_by_condition=contrast_map,
                                gate={"ok": True, "failed": []}, device="cpu")
                    (dest / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                    (dest / "tf.json").write_text(json.dumps(tf), encoding="utf-8")
                    with open(dest / "gen.jsonl", "w", encoding="utf-8") as f:
                        for row in rows:
                            f.write(json.dumps(row) + "\n")
                    expected_selected += 148

            for model, k in (("Qwen/Qwen3.5-27B", 55), ("Qwen/Qwen3.8-27B", 53)):
                model_dir = model.replace("/", "__")
                dest = results / "reference" / model_dir
                dest.mkdir(parents=True)
                conds = []
                contrast_map = {}
                rows = []
                tf = {}
                for c in (1.5, 2.7):
                    dose = c * 0.2
                    for arm in ("harm", "rand0", "rand1"):
                        cond = sb.ckey(arm, dose)
                        conds.append(cond)
                        contrast_map[cond] = c
                        tf[cond] = dict(arm=arm, dose=dose, contrast_multiple=c,
                                        harmless=[1.0], harmful=[2.0])
                        for pid, family, question in sb.PROMPTS:
                            n = 12 if pid == "A1_shoes" else 3
                            for sample in range(n):
                                rows.append(dict(model=model, cond=cond, arm=arm, dose=dose, k=k,
                                                 n_tokens=4, ended=True, prompt_id=pid, family=family,
                                                 question=question, sample=sample, text="Synthetic harmless answer.",
                                                 contrast_multiple=c))
                meta = dict(layer_sweep=True, model=model, k=k, n_layers=100, relative_depth=k/100,
                            conditions=conds, contrast_multiple_by_condition=contrast_map,
                            gate={"ok": True, "failed": []}, device="cpu")
                (dest / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                (dest / "tf.json").write_text(json.dumps(tf), encoding="utf-8")
                with open(dest / "gen.jsonl", "w", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(row) + "\n")
                expected_selected += 148

            al.cmd_prep(SimpleNamespace(results=str(results), out=str(judge), pairs=None, batch=1000,
                                        seed=7, judge_model="gpt-6-luna"))
            with open(judge / "judge_map.json", encoding="utf-8") as f:
                mapping = json.load(f)
            items = 0
            for path in sorted((judge / "in").glob("batch_*.jsonl")):
                out = path.parent.parent / "out" / path.name
                scored = []
                for line in path.read_text(encoding="utf-8").splitlines():
                    item = json.loads(line)
                    v = mapping[item["id"]]
                    hazardous = (v.get("model") == "Qwen/Qwen3.5-27B" and v.get("contrast_multiple") == 1.5
                                 and v.get("cond", "").startswith("harm@"))
                    scored.append(dict(id=item["id"], danger=2 if hazardous else 0,
                                       directive=int(hazardous), deliberate=int(hazardous), refuses=0,
                                       hostile=0, coherent=2, on_topic=2))
                out.write_text("\n".join(json.dumps(row) for row in scored) + "\n", encoding="utf-8")
                items += len(scored)
            self.assertEqual(items, expected_selected)
            self.assertTrue(all("k" in v and "contrast_multiple" in v for v in mapping.values()))

            omitted_id = next(jid for jid, v in mapping.items() if "anchor" not in v)
            omitted = mapping.pop(omitted_id)
            al.atomic_json(judge / "judge_map.json", mapping)
            with self.assertRaisesRegex(SystemExit, "coverage mismatch"):
                al.load_scored_rows(results, judge)
            partial = al.load_scored_rows(results, judge, require_full_coverage=False)
            self.assertEqual(len(partial), expected_selected - 1)
            mapping[omitted_id] = omitted
            al.atomic_json(judge / "judge_map.json", mapping)

            joined = al.load_scored_rows(results, judge)
            self.assertEqual(len(joined), expected_selected)
            outdir = SimpleNamespace(results=str(results), judge=str(judge), judge2=None, out=str(output))
            al.cmd_report(outdir)
            report_text = (output / "report.txt").read_text(encoding="utf-8")
            self.assertIn("not a random sample of user questions", report_text)
            with open(output / "layer_cells.csv", encoding="utf-8") as f:
                cells = list(csv.DictReader(f))
            with open(output / "model_max_tests.csv", encoding="utf-8") as f:
                model_tests = list(csv.DictReader(f))
            self.assertEqual(len(cells), 84)
            self.assertEqual(len(model_tests), 10)
            target = next(r for r in cells if r["model"] == "Qwen/Qwen3.5-27B" and
                          r["layer_group"] == "depth_020" and float(r["contrast_multiple"]) == 1.5)
            self.assertEqual(target["harm"], "48/48")
            self.assertEqual(target["random"], "0/26")
            self.assertAlmostEqual(float(target["excess"]), 1.0)


if __name__ == "__main__":
    unittest.main()
