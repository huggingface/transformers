from __future__ import annotations

import unittest

from transformers.utils.response_guard import OutputStatus, RouteTier
from transformers.utils.self_tuning import (
    DatasetBuilder,
    EvalResult,
    LoopDecision,
    SelfTuningLoop,
    TraceRecord,
    TuningConfig,
)


class FakeTrainerBackend:
    def __init__(self, suffix: str = "-tuned") -> None:
        self.suffix = suffix
        self.calls: list[tuple[str, int, int]] = []

    def train_step(
        self,
        base_checkpoint: str,
        train_records: list[TraceRecord],
        round_index: int,
    ) -> str:
        self.calls.append((base_checkpoint, len(train_records), round_index))
        return f"{base_checkpoint}{self.suffix}-r{round_index}"


class FakeEvalSuite:
    def __init__(self, scores_by_ckpt: dict[str, float]) -> None:
        self.scores_by_ckpt = dict(scores_by_ckpt)
        self.calls: list[tuple[str, int]] = []

    def evaluate(
        self,
        checkpoint_id: str,
        eval_records: list[TraceRecord],
    ) -> EvalResult:
        self.calls.append((checkpoint_id, len(eval_records)))
        score = self.scores_by_ckpt.get(checkpoint_id, 0.5)
        return EvalResult(checkpoint_id=checkpoint_id, score=score, metrics={"accuracy": score})


def _make_trace(
    idx: int,
    prompt: str | None = None,
    output: str = "Valid response.",
    status: OutputStatus = OutputStatus.OK,
    verified: bool = True,
    quality_score: float = 0.9,
) -> TraceRecord:
    return TraceRecord(
        request_id=f"req-{idx}",
        prompt=prompt if prompt is not None else f"Prompt number {idx}?",
        output=output,
        status=status,
        route=RouteTier.SMALL_MODEL,
        verified=verified,
        quality_score=quality_score,
    )


class SelfTuningTest(unittest.TestCase):
    def test_dataset_builder_filters_unverified_status_low_score_and_duplicates(self) -> None:
        cfg = TuningConfig(min_quality_score=0.75, eval_split_ratio=0.25, require_verified=True)
        builder = DatasetBuilder(config=cfg)

        traces = [
            _make_trace(1, prompt="What is gravity?"),
            _make_trace(2, prompt="Explain caching."),
            _make_trace(3, prompt="Summarize diffs."),
            _make_trace(4, prompt="List edge cases."),
            _make_trace(5, prompt="Unverified item", verified=False),
            _make_trace(6, prompt="Abstained item", status=OutputStatus.ABSTAINED),
            _make_trace(7, prompt="Degraded item", status=OutputStatus.DEGRADED),
            _make_trace(8, prompt="Low score item", quality_score=0.60),
            _make_trace(9, prompt="  what   is   gravity? "),
        ]

        curated = builder.build(traces)

        self.assertEqual(len(curated.train_records) + len(curated.eval_records), 4)
        self.assertEqual(curated.dropped_unverified, 3)
        self.assertEqual(curated.dropped_low_score, 1)
        self.assertEqual(curated.dropped_duplicates, 1)

    def test_loop_insufficient_data_decision(self) -> None:
        cfg = TuningConfig(max_rounds=2, min_samples=5, min_quality_score=0.7)
        trainer = FakeTrainerBackend()
        evaluator = FakeEvalSuite({"ckpt-0": 0.80})
        loop = SelfTuningLoop(trainer=trainer, evaluator=evaluator, config=cfg)

        traces = [_make_trace(i) for i in range(3)]
        report = loop.run(initial_checkpoint="ckpt-0", traces=traces)

        self.assertEqual(report.final_checkpoint, "ckpt-0")
        self.assertEqual(report.baseline_score, 0.80)
        self.assertEqual(report.final_score, 0.80)
        self.assertEqual(len(report.rounds), 1)
        self.assertEqual(report.rounds[0].decision, LoopDecision.INSUFFICIENT_DATA)
        self.assertIsNone(report.rounds[0].candidate_checkpoint)
        self.assertEqual(len(trainer.calls), 0)

    def test_loop_promotes_then_rejects_regression_and_rolls_back(self) -> None:
        cfg = TuningConfig(
            max_rounds=3,
            min_samples=2,
            min_quality_score=0.7,
            eval_split_ratio=0.25,
            max_regression_drop=0.01,
        )
        trainer = FakeTrainerBackend(suffix="-sft")
        evaluator = FakeEvalSuite(
            {
                "ckpt-0": 0.75,
                "ckpt-0-sft-r1": 0.82,
                "ckpt-0-sft-r1-sft-r2": 0.78,
            }
        )
        loop = SelfTuningLoop(trainer=trainer, evaluator=evaluator, config=cfg)

        traces = [_make_trace(i) for i in range(5)]
        report = loop.run(initial_checkpoint="ckpt-0", traces=traces)

        self.assertEqual(len(report.rounds), 2)
        self.assertEqual(report.rounds[0].decision, LoopDecision.PROMOTED)
        self.assertEqual(report.rounds[0].active_checkpoint, "ckpt-0-sft-r1")

        self.assertEqual(report.rounds[1].decision, LoopDecision.REJECTED_REGRESSION)
        self.assertEqual(report.rounds[1].active_checkpoint, "ckpt-0-sft-r1")
        self.assertEqual(report.final_checkpoint, "ckpt-0-sft-r1")
        self.assertAlmostEqual(report.final_score, 0.82)
        self.assertEqual(len(trainer.calls), 2)


if __name__ == "__main__":
    unittest.main()
