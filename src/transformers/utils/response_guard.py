from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from .logging import get_logger


logger = get_logger(__name__)

__all__ = [
    "CalcRunner",
    "ClaimVerifier",
    "ContextBudgeter",
    "GenerationClient",
    "GuardConfig",
    "GuardOutcome",
    "GuardRequest",
    "GuardTelemetry",
    "OutputStatus",
    "ResponseGuard",
    "RouteTier",
    "TaskRouter",
]


class RouteTier(str, Enum):
    """Execution tier selected before model generation."""

    DETERMINISTIC = "deterministic"
    SMALL_MODEL = "small_model"
    LARGE_MODEL = "large_model"


class OutputStatus(str, Enum):
    """Final disposition of a guarded response."""

    OK = "ok"
    DEGRADED = "degraded"
    ABSTAINED = "abstained"


@dataclass
class GuardRequest:
    """Input specification for a single guarded generation request."""

    request_id: str
    prompt: str
    latency_budget_ms: float = 2500.0
    max_cost_usd: float = 0.05
    requires_grounding: bool = False
    sources: list[str] = field(default_factory=list)
    context_spans: list[str] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)


@dataclass
class GuardTelemetry:
    """Execution metrics recorded for a request."""

    request_id: str
    route: RouteTier
    status: OutputStatus
    estimated_prompt_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit: bool = False
    tool_calls: int = 0
    retries: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class GuardOutcome:
    """Result returned by ResponseGuard.run."""

    status: OutputStatus
    output: str
    telemetry: GuardTelemetry
    unsupported_claims: list[str] = field(default_factory=list)


@dataclass
class GuardConfig:
    """Configuration parameters for ResponseGuard."""

    max_retries: int = 2
    max_context_tokens: int = 2000
    max_output_tokens: int = 512
    short_prompt_word_limit: int = 35
    long_prompt_word_limit: int = 180
    tight_latency_ms: float = 400.0
    cost_per_1k_tokens: dict[RouteTier, float] = field(
        default_factory=lambda: {
            RouteTier.DETERMINISTIC: 0.0,
            RouteTier.SMALL_MODEL: 0.0002,
            RouteTier.LARGE_MODEL: 0.0030,
        }
    )


class GenerationClient(Protocol):
    """Protocol for text generation backends."""

    def generate(
        self,
        model_tier: RouteTier,
        system_prompt: str,
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> tuple[str, int, int]: ...


class CalcRunner(Protocol):
    """Protocol for deterministic expression evaluation."""

    def run_calc(self, expression: str) -> tuple[bool, str]: ...


class ClaimVerifier(Protocol):
    """Protocol for checking draft claims against sources or external lookup."""

    def verify(
        self,
        draft: str,
        sources: list[str],
        allow_external_lookup: bool,
    ) -> tuple[bool, bool, list[str]]: ...


class TaskRouter:
    """Routes requests across deterministic, small-model, and large-model tiers."""

    _ARITHMETIC_RE = re.compile(r"^\s*[\d\s\+\-\*\/\^\(\)\.%]+\s*=\s*\??\s*$")

    def __init__(
        self,
        high_risk_pattern: re.Pattern[str] | None = None,
        short_prompt_word_limit: int = 35,
        long_prompt_word_limit: int = 180,
        tight_latency_ms: float = 400.0,
    ) -> None:
        self.high_risk_pattern = high_risk_pattern
        self.short_prompt_word_limit = short_prompt_word_limit
        self.long_prompt_word_limit = long_prompt_word_limit
        self.tight_latency_ms = tight_latency_ms

    def route(self, request: GuardRequest) -> tuple[RouteTier, str]:
        prompt = request.prompt.strip()
        word_count = len(prompt.split())

        if self._ARITHMETIC_RE.match(prompt):
            return RouteTier.DETERMINISTIC, "pure_arithmetic_expression"

        high_risk = bool(self.high_risk_pattern and self.high_risk_pattern.search(prompt))
        if request.requires_grounding or high_risk or word_count > self.long_prompt_word_limit:
            if request.latency_budget_ms < self.tight_latency_ms and word_count > 120:
                return RouteTier.SMALL_MODEL, "tight_latency_override"
            return RouteTier.LARGE_MODEL, "high_complexity_or_grounding_risk"

        if word_count <= self.short_prompt_word_limit and not request.context_spans:
            return RouteTier.SMALL_MODEL, "bounded_short_prompt"

        return RouteTier.SMALL_MODEL, "default_small_first"


class ContextBudgeter:
    """Selects top-overlapping context spans, compacts older history, and caches OK outputs."""

    def __init__(self, max_context_tokens: int = 2000) -> None:
        self.max_context_tokens = max_context_tokens
        self._cache: dict[str, GuardOutcome] = {}

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    def cache_key(self, request: GuardRequest, route: RouteTier) -> str:
        canonical = json.dumps(
            {
                "route": route.value,
                "requires_grounding": request.requires_grounding,
                "prompt": request.prompt,
                "sources": request.sources,
                "context_spans": request.context_spans,
                "history": request.history,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get_cached(self, key: str, request_id: str) -> GuardOutcome | None:
        cached = self._cache.get(key)
        if cached is None:
            return None
        telemetry = GuardTelemetry(
            request_id=request_id,
            route=cached.telemetry.route,
            status=cached.telemetry.status,
            cache_hit=True,
            latency_ms=0.1,
            estimated_cost_usd=0.0,
            notes=["served_from_exact_cache"],
        )
        return GuardOutcome(
            status=cached.status,
            output=cached.output,
            telemetry=telemetry,
            unsupported_claims=list(cached.unsupported_claims),
        )

    def put_cached(self, key: str, outcome: GuardOutcome) -> None:
        if outcome.status == OutputStatus.OK:
            self._cache[key] = outcome

    def build_messages(self, request: GuardRequest) -> tuple[list[dict[str, str]], int]:
        prompt_terms = {w.lower() for w in re.findall(r"\w{3,}", request.prompt)}
        ranked_spans = sorted(
            request.context_spans,
            key=lambda span: sum(1 for term in prompt_terms if term in span.lower()),
            reverse=True,
        )

        budget_left = self.max_context_tokens - self.estimate_tokens(request.prompt)
        selected_spans: list[str] = []
        for span in ranked_spans:
            cost = self.estimate_tokens(span)
            if cost <= budget_left:
                selected_spans.append(span)
                budget_left -= cost

        recent_turns = request.history[-2:] if request.history else []
        older_turns = request.history[:-2] if len(request.history) > 2 else []

        messages: list[dict[str, str]] = []
        if older_turns and budget_left > 40:
            compacted = " ; ".join(
                f"{turn.get('role', 'user')}: {turn.get('content', '')[:80].strip()}"
                for turn in older_turns
            )
            compacted_msg = f"[Earlier turns compacted] {compacted[:400]}"
            c_tokens = self.estimate_tokens(compacted_msg)
            if c_tokens <= budget_left:
                messages.append({"role": "system", "content": compacted_msg})
                budget_left -= c_tokens

        for turn in recent_turns:
            content = turn.get("content", "")
            t_tokens = self.estimate_tokens(content)
            if t_tokens <= budget_left:
                messages.append({"role": turn.get("role", "user"), "content": content})
                budget_left -= t_tokens

        user_content = request.prompt
        if selected_spans:
            joined_ctx = "\n---\n".join(selected_spans)
            user_content = f"Relevant Context:\n{joined_ctx}\n\nTask:\n{request.prompt}"

        messages.append({"role": "user", "content": user_content})
        total_est_tokens = sum(self.estimate_tokens(m["content"]) for m in messages)
        return messages, total_est_tokens


class ResponseGuard:
    """Coordinates routing, context budgeting, calc tool retries, claim checks, and telemetry."""

    _CALC_LINE_RE = re.compile(r"CALC:\s*([^\n]+)")

    def __init__(
        self,
        model_client: GenerationClient,
        calc_runner: CalcRunner,
        claim_verifier: ClaimVerifier,
        config: GuardConfig | None = None,
        router: TaskRouter | None = None,
    ) -> None:
        self.config = config or GuardConfig()
        self.model_client = model_client
        self.calc_runner = calc_runner
        self.claim_verifier = claim_verifier
        self.router = router or TaskRouter(
            short_prompt_word_limit=self.config.short_prompt_word_limit,
            long_prompt_word_limit=self.config.long_prompt_word_limit,
            tight_latency_ms=self.config.tight_latency_ms,
        )
        self.budgeter = ContextBudgeter(max_context_tokens=self.config.max_context_tokens)

    @classmethod
    def _extract_calc_requests(cls, text: str) -> list[str]:
        return [match.group(1).strip() for match in cls._CALC_LINE_RE.finditer(text) if match.group(1).strip()]

    @staticmethod
    def _strip_code_fence(raw: str) -> str:
        cleaned = raw.strip()
        if cleaned.startswith("```") and cleaned.endswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3:
                cleaned = "\n".join(lines[1:-1]).strip()
        return cleaned

    def _estimate_cost(self, route: RouteTier, prompt_tokens: int, completion_tokens: int) -> float:
        rate = self.config.cost_per_1k_tokens.get(route, 0.0)
        return round(((prompt_tokens + completion_tokens) / 1000.0) * rate, 6)

    def _finalize(
        self,
        start_time: float,
        route: RouteTier,
        status: OutputStatus,
        output: str,
        telemetry: GuardTelemetry,
        retries_used: int,
        degraded_reasons: list[str],
        unsupported_claims: list[str] | None = None,
    ) -> GuardOutcome:
        if degraded_reasons and status == OutputStatus.OK:
            status = OutputStatus.DEGRADED
        telemetry.status = status
        telemetry.retries = retries_used
        telemetry.latency_ms = (time.perf_counter() - start_time) * 1000
        telemetry.estimated_cost_usd = self._estimate_cost(
            route, telemetry.prompt_tokens, telemetry.completion_tokens
        )
        telemetry.notes.extend(degraded_reasons)
        logger.debug(
            "ResponseGuard request=%s route=%s status=%s latency_ms=%.2f cost=%.6f",
            telemetry.request_id,
            route.value,
            status.value,
            telemetry.latency_ms,
            telemetry.estimated_cost_usd,
        )
        return GuardOutcome(
            status=status,
            output=output,
            telemetry=telemetry,
            unsupported_claims=unsupported_claims or [],
        )

    def run(self, request: GuardRequest) -> GuardOutcome:
        start_time = time.perf_counter()
        route, reason = self.router.route(request)
        telemetry = GuardTelemetry(
            request_id=request.request_id,
            route=route,
            status=OutputStatus.OK,
            notes=[f"route_reason={reason}"],
        )

        if route == RouteTier.DETERMINISTIC:
            expr = request.prompt.rsplit("=", 1)[0].strip()
            ok, calc_out = self.calc_runner.run_calc(expr)
            telemetry.tool_calls += 1
            if ok:
                telemetry.notes.append("deterministic_calc_success")
                return self._finalize(start_time, route, OutputStatus.OK, calc_out, telemetry, 0, [])
            telemetry.notes.append("deterministic_calc_failed")
            return self._finalize(
                start_time,
                route,
                OutputStatus.ABSTAINED,
                "Unable to compute exact result reliably; abstaining rather than guessing.",
                telemetry,
                0,
                [],
            )

        cache_key = self.budgeter.cache_key(request, route)
        cached = self.budgeter.get_cached(cache_key, request.request_id)
        if cached is not None:
            cached.telemetry.latency_ms = (time.perf_counter() - start_time) * 1000
            return cached

        messages, est_prompt_tokens = self.budgeter.build_messages(request)
        telemetry.estimated_prompt_tokens = est_prompt_tokens

        system_prompt = (
            "Answer concisely and accurately. For arithmetic, emit a line 'CALC: <expression>'. "
            "Do not invent facts absent from context unless asked."
        )

        draft = ""
        retries_used = 0
        degraded_reasons: list[str] = []

        for attempt in range(self.config.max_retries + 1):
            current_cost = self._estimate_cost(route, telemetry.prompt_tokens, telemetry.completion_tokens)
            if current_cost > request.max_cost_usd:
                degraded_reasons.append("cost_budget_exceeded")
                break

            elapsed_ms = (time.perf_counter() - start_time) * 1000
            if elapsed_ms > request.latency_budget_ms and attempt > 0:
                degraded_reasons.append("latency_budget_exceeded_during_retry")
                break

            if attempt > 0:
                retries_used += 1

            raw_out, p_tok, c_tok = self.model_client.generate(
                model_tier=route,
                system_prompt=system_prompt,
                messages=messages,
                max_tokens=self.config.max_output_tokens,
            )
            telemetry.prompt_tokens += p_tok
            telemetry.completion_tokens += c_tok

            parsed = self._strip_code_fence(raw_out)
            calc_exprs = self._extract_calc_requests(parsed)
            if calc_exprs:
                resolved: dict[str, str] = {}
                calc_failed = False
                for expr in calc_exprs:
                    ok, calc_val = self.calc_runner.run_calc(expr)
                    telemetry.tool_calls += 1
                    if not ok:
                        calc_failed = True
                        break
                    resolved[expr] = calc_val

                if not calc_failed:
                    def _replace_calc(match: re.Match[str]) -> str:
                        expr = match.group(1).strip()
                        return f"Result: {resolved.get(expr, expr)}"

                    parsed = self._CALC_LINE_RE.sub(_replace_calc, parsed)
                else:
                    degraded_reasons.append("calc_tool_failed")
                    messages.append({"role": "assistant", "content": parsed})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Calculator tool failed on that expression. Simplify or state uncertainty.",
                        }
                    )
                    continue

            draft = parsed
            break

        if not draft.strip():
            return self._finalize(
                start_time,
                route,
                OutputStatus.ABSTAINED,
                "No reliable response could be produced within budget and tool constraints.",
                telemetry,
                retries_used,
                degraded_reasons or ["empty_draft"],
            )

        unsupported: list[str] = []
        if request.requires_grounding or route == RouteTier.LARGE_MODEL:
            all_supported, verifier_healthy, unsupported = self.claim_verifier.verify(
                draft=draft,
                sources=request.sources + request.context_spans,
                allow_external_lookup=request.requires_grounding,
            )
            if not verifier_healthy:
                degraded_reasons.append("claim_verifier_degraded")

            if request.requires_grounding and not all_supported:
                return self._finalize(
                    start_time,
                    route,
                    OutputStatus.ABSTAINED,
                    "Abstained: one or more claims could not be verified against available sources.",
                    telemetry,
                    retries_used,
                    degraded_reasons + ["unsupported_claims_blocked"],
                    unsupported_claims=unsupported,
                )

            if not verifier_healthy or not all_supported:
                if not all_supported:
                    degraded_reasons.append("partial_claim_support")
                return self._finalize(
                    start_time,
                    route,
                    OutputStatus.DEGRADED,
                    draft,
                    telemetry,
                    retries_used,
                    degraded_reasons,
                    unsupported_claims=unsupported,
                )

        outcome = self._finalize(
            start_time,
            route,
            OutputStatus.OK,
            draft,
            telemetry,
            retries_used,
            degraded_reasons,
            unsupported_claims=unsupported,
        )
        self.budgeter.put_cached(cache_key, outcome)
        return outcome
