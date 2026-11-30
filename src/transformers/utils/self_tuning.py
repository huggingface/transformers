from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from .logging import get_logger
from .response_guard import OutputStatus, RouteTier


logger = get_logger(__name__)

__all__ = [
    "CuratedDataset",
    "DatasetBuilder",
    "EvalResult",
    "EvalSuite",
    "LoopDecision",
    "LoopReport",
    "RoundSummary",
    "SelfTuningLoop",
    "TraceRecord",
    "TrainerBackend",
    "TuningConfig",
]


class LoopDecision(str, Enum):
    """Disposition of a single self-fine-tuning round."""

    PROMOTED = "promoted"
    REJECTED_REGRESSION = "rejected_regression"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass
class TraceRecord:
    """Captured execution trace eligible for curation or regression tracking."""

    request_id: str
    prompt: str
    output: str
    status: OutputStatus = OutputStatus.OK
    route: RouteTier = RouteTier.SMALL_MODEL
    verified: bool = False
    quality_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CuratedDataset:
    """Train and held-out evaluation splits built from eligible traces."""

    train_records: list[TraceRecord]
    eval_records: list[TraceRecord]
    dropped_unverified: int = 0
    dropped_low_score: int = 0
    dropped_duplicates: int = 0


@dataclass
class EvalResult:
    """Evaluation metrics for a candidate or baseline checkpoint."""

    checkpoint_id: str
    score: float
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class TuningConfig:
    """Thresholds and bounds controlling a self-fine-tuning loop."""

    max_rounds: int = 2
    min_samples: int = 8
    min_quality_score: float = 0.75
    eval_split_ratio: float = 0.2
    max_regression_drop: float = 0.01
    require_verified: bool = True
    allowed_statuses: tuple[OutputStatus, ...] = (OutputStatus.OK,)


@dataclass
class RoundSummary:
    """Per-round outcome and telemetry."""

    round_index: int
    decision: LoopDecision
    active_checkpoint: str
    candidate_checkpoint: str | None
    baseline_score: float
    candidate_score: float
    train_count: int
    eval_count: int
    duration_ms: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class LoopReport:
    """Overall summary returned after completing tuning rounds."""

    initial_checkpoint: str
    final_checkpoint: str
    baseline_score: float
    final_score: float
    rounds: list[RoundSummary] = field(default_factory=list)


class TrainerBackend(Protocol):
    """Protocol for running supervised or preference fine-tuning on curated samples."""

    def train_step(
        self,
        base_checkpoint: str,
        train_records: list[TraceRecord],
        round_index: int,
    ) -> str: ...


class EvalSuite(Protocol):
    """Protocol for evaluating a checkpoint against held-out and benchmark samples."""

    def evaluate(
        self,
        checkpoint_id: str,
        eval_records: list[TraceRecord],
    ) -> EvalResult: ...


class DatasetBuilder:
    """Filters, deduplicates, and splits execution traces without data leakage."""

    def __init__(self, config: TuningConfig | None = None) -> None:
        self.config = config or TuningConfig()

    @staticmethod
    def _prompt_fingerprint(prompt: str) -> str:
        normalized = " ".join(prompt.strip().lower().split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def build(self, traces: list[TraceRecord]) -> CuratedDataset:
        train_records: list[TraceRecord] = []
        eval_records: list[TraceRecord] = []
        seen_fingerprints: set[str] = set()

        dropped_unverified = 0
        dropped_low_score = 0
        dropped_duplicates = 0
        eligible: list[TraceRecord] = []

        for rec in traces:
            if rec.status not in self.config.allowed_statuses:
                dropped_unverified += 1
                continue
            if self.config.require_verified and not rec.verified:
                dropped_unverified += 1
                continue
            if not rec.prompt.strip() or not rec.output.strip():
                dropped_unverified += 1
                continue
            if rec.quality_score < self.config.min_quality_score:
                dropped_low_score += 1
                continue

            fp = self._prompt_fingerprint(rec.prompt)
            if fp in seen_fingerprints:
                dropped_duplicates += 1
                continue
            seen_fingerprints.add(fp)
            eligible.append(rec)

        if len(eligible) >= 2 and self.config.eval_split_ratio > 0.0:
            raw_eval_count = int(round(len(eligible) * self.config.eval_split_ratio))
            eval_count = max(1, min(len(eligible) - 1, raw_eval_count))
            eval_records = eligible[:eval_count]
            train_records = eligible[eval_count:]
        else:
            train_records = eligible
            eval_records = []

        return CuratedDataset(
            train_records=train_records,
            eval_records=eval_records,
            dropped_unverified=dropped_unverified,
            dropped_low_score=dropped_low_score,
            dropped_duplicates=dropped_duplicates,
        )


class SelfTuningLoop:
    """Runs bounded self-fine-tuning rounds gated by held-out evaluation and rollback."""

    def __init__(
        self,
        trainer: TrainerBackend,
        evaluator: EvalSuite,
        config: TuningConfig | None = None,
        dataset_builder: DatasetBuilder | None = None,
    ) -> None:
        self.trainer = trainer
        self.evaluator = evaluator
        self.config = config or TuningConfig()
        self.dataset_builder = dataset_builder or DatasetBuilder(self.config)

    def run(
        self,
        initial_checkpoint: str,
        traces: list[TraceRecord],
        benchmark_records: list[TraceRecord] | None = None,
    ) -> LoopReport:
        active_checkpoint = initial_checkpoint
        extra_eval = list(benchmark_records or [])
        dataset = self.dataset_builder.build(traces)
        combined_eval = list(dataset.eval_records) + extra_eval

        baseline_eval = self.evaluator.evaluate(active_checkpoint, combined_eval)
        best_score = baseline_eval.score
        baseline_score = baseline_eval.score

        summaries: list[RoundSummary] = []

        for round_idx in range(1, self.config.max_rounds + 1):
            t0 = time.perf_counter()
            reasons: list[str] = []

            if len(dataset.train_records) < self.config.min_samples:
                reasons.append(
                    f"train_samples={len(dataset.train_records)} < min_samples={self.config.min_samples}"
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000
                summaries.append(
                    RoundSummary(
                        round_index=round_idx,
                        decision=LoopDecision.INSUFFICIENT_DATA,
                        active_checkpoint=active_checkpoint,
                        candidate_checkpoint=None,
                        baseline_score=best_score,
                        candidate_score=best_score,
                        train_count=len(dataset.train_records),
                        eval_count=len(combined_eval),
                        duration_ms=elapsed_ms,
                        reasons=reasons,
                    )
                )
                break

            candidate_ckpt = self.trainer.train_step(
                base_checkpoint=active_checkpoint,
                train_records=dataset.train_records,
                round_index=round_idx,
            )
            candidate_eval = self.evaluator.evaluate(candidate_ckpt, combined_eval)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            min_acceptable = best_score - self.config.max_regression_drop
            if candidate_eval.score >= min_acceptable:
                reasons.append(
                    f"candidate_score={candidate_eval.score:.4f} >= threshold={min_acceptable:.4f}"
                )
                active_checkpoint = candidate_ckpt
                best_score = candidate_eval.score
                decision = LoopDecision.PROMOTED
            else:
                reasons.append(
                    f"candidate_score={candidate_eval.score:.4f} < threshold={min_acceptable:.4f}"
                )
                decision = LoopDecision.REJECTED_REGRESSION

            logger.debug(
                "SelfTuningLoop round=%d decision=%s active=%s score=%.4f",
                round_idx,
                decision.value,
                active_checkpoint,
                best_score,
            )

            summaries.append(
                RoundSummary(
                    round_index=round_idx,
                    decision=decision,
                    active_checkpoint=active_checkpoint,
                    candidate_checkpoint=candidate_ckpt,
                    baseline_score=baseline_eval.score,
                    candidate_score=candidate_eval.score,
                    train_count=len(dataset.train_records),
                    eval_count=len(combined_eval),
                    duration_ms=elapsed_ms,
                    reasons=reasons,
                )
            )

            if decision == LoopDecision.REJECTED_REGRESSION:
                break

        return LoopReport(
            initial_checkpoint=initial_checkpoint,
            final_checkpoint=active_checkpoint,
            baseline_score=baseline_score,
            final_score=best_score,
            rounds=summaries,
        )
