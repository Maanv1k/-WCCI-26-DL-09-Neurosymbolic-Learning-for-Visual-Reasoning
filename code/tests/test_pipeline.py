"""Unit and integration tests for WCCI-26-DL-09 neurosymbolic pipeline."""

from pathlib import Path
import sys
import tempfile
import unittest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import ProjectConfig
from dataset import generate_synthetic_clevr_subset, load_clevr_questions, load_clevr_scenes
from evaluate import run_evaluation_from_paths
from metrics import compute_accuracy, compute_eslp, stepwise_similarity, summarize_scores
from neurosymbolic import CLEVRSceneGraph, NeurosymbolicReasoner, execute_program, parse_question_to_program
from paraphraser import generate_noisy_paraphrases, generate_paraphrases


class TestMetrics(unittest.TestCase):
    def test_stepwise_similarity_bounds_and_exact_match(self) -> None:
        t0 = ["scene", "filter_color(red)", "relate(left)", "count"]
        self.assertEqual(stepwise_similarity(t0, t0), 1.0)
        self.assertEqual(stepwise_similarity(t0, ["scene", "count"]), 0.5)
        self.assertEqual(stepwise_similarity(t0, ["query_shape"]), 0.0)
        self.assertEqual(stepwise_similarity([], []), 1.0)

    def test_compute_eslp_and_summary(self) -> None:
        t0 = ["scene", "filter_color(red)", "relate(left)", "count"]
        eslp = compute_eslp(t0, [t0, ["scene", "filter_color(red)", "count", "exist"]])
        self.assertAlmostEqual(eslp, 0.875)
        stats = summarize_scores([1.0, 0.5])
        self.assertAlmostEqual(stats["mean"], 0.75)
        self.assertAlmostEqual(stats["variance"], 0.0625)

    def test_compute_accuracy(self) -> None:
        self.assertAlmostEqual(compute_accuracy(["yes", "2", "red"], ["Yes", "2", "blue"]), 2 / 3)

    def test_empty_inputs_edge_cases(self) -> None:
        self.assertEqual(stepwise_similarity([], ["scene"]), 0.0)
        self.assertEqual(compute_eslp(["scene"], []), 0.0)
        self.assertEqual(compute_accuracy([], []), 0.0)
        self.assertEqual(
            summarize_scores([]),
            {"mean": 0.0, "variance": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "count": 0},
        )


class TestParaphraserAndNeurosymbolic(unittest.TestCase):
    def setUp(self) -> None:
        self.scene = CLEVRSceneGraph({
            "image_filename": "img_0.png",
            "objects": [
                {"color": "red", "shape": "cube", "size": "large", "material": "metal", "3d_coords": [-1.5, 0.0, 0.3]},
                {"color": "blue", "shape": "sphere", "size": "small", "material": "rubber", "3d_coords": [1.5, 0.0, 0.3]},
            ],
        })
        self.reasoner = NeurosymbolicReasoner({"img_0.png": self.scene}, allow_relations=True)

    def test_paraphrases_count_and_uniqueness(self) -> None:
        q = "Is there a red cube left of the blue sphere?"
        paraphrases = generate_paraphrases(q, k=3)
        self.assertEqual(len(paraphrases), 3)
        self.assertEqual(len(set(paraphrases)), 3)

        noisy = generate_noisy_paraphrases(q, k=3)
        self.assertEqual(len(noisy), 3)

    def test_neurosymbolic_paraphrase_invariance(self) -> None:
        q0 = "Is there a red cube left of the blue sphere?"
        ans0, trace0 = self.reasoner.predict("img_0.png", q0)
        self.assertEqual(ans0, "yes")
        self.assertIn("relate(left)", trace0)

        p_traces = [self.reasoner.predict("img_0.png", p)[1] for p in generate_paraphrases(q0, k=3)]
        self.assertEqual(compute_eslp(trace0, p_traces), 1.0)

    def test_ablation_disables_relations(self) -> None:
        q0 = "Is there a red cube left of the blue sphere?"
        prog = parse_question_to_program(q0, allow_relations=False)
        self.assertFalse(any(op.startswith("relate(") for op in prog))
        ans, _ = execute_program(self.scene, prog)
        self.assertIn(ans, ("yes", "no"))


class TestEndToEndSyntheticEvaluation(unittest.TestCase):
    def test_synthetic_clevr_evaluation_generates_tables_and_figures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            clevr_root = generate_synthetic_clevr_subset(tmp_path / "clevr", num_images=8, questions_per_image=4)
            qs = load_clevr_questions(clevr_root / "questions" / "CLEVR_train_questions.json")
            scenes = load_clevr_scenes(clevr_root / "scenes" / "CLEVR_train_scenes.json")
            self.assertEqual(len(qs), 32)
            self.assertEqual(len(scenes), 8)

            cfg = ProjectConfig(
                eval_subset_size=16,
                output_dir=tmp_path / "results",
                weights_dir=tmp_path / "results" / "weights",
                figures_dir=tmp_path / "results" / "figures",
                tables_dir=tmp_path / "results" / "tables",
            )
            rows = run_evaluation_from_paths(
                clevr_root / "questions" / "CLEVR_train_questions.json",
                clevr_root / "scenes" / "CLEVR_train_scenes.json",
                cfg=cfg,
            )
            self.assertEqual(len(rows), 3)
            self.assertGreaterEqual(rows[0]["eslp_mean"], 0.99)
            self.assertTrue((cfg.tables_dir / "quantitative_results.csv").exists())
            self.assertTrue((cfg.tables_dir / "quantitative_results.md").exists())
            self.assertTrue((cfg.figures_dir / "fig1_pipeline.png").exists())
            self.assertTrue((cfg.figures_dir / "fig2_eslp_comparison.png").exists())
            self.assertTrue((cfg.figures_dir / "fig3_trace_examples.png").exists())


if __name__ == "__main__":
    unittest.main()
