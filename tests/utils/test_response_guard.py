from __future__ import annotations

import unittest

from transformers.utils.response_guard import (
    GuardConfig,
    GuardRequest,
    OutputStatus,
    ResponseGuard,
    RouteTier,
)


class FakeModelClient:
    def __init__(self, responses: list[tuple[str, int, int]]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[RouteTier, str, list[dict[str, str]], int]] = []

    def generate(
        self,
        model_tier: RouteTier,
        system_prompt: str,
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> tuple[str, int, int]:
        self.calls.append((model_tier, system_prompt, list(messages), max_tokens))
        if not self._responses:
            return ("Default answer.", 20, 10)
        return self._responses.pop(0)


class FakeCalcRunner:
    def __init__(self, should_succeed: bool = True, fixed_value: str = "42") -> None:
        self.should_succeed = should_succeed
        self.fixed_value = fixed_value
        self.expressions: list[str] = []

    def run_calc(self, expression: str) -> tuple[bool, str]:
        self.expressions.append(expression)
        if not self.should_succeed:
            return (False, "")
        return (True, self.fixed_value)


class FakeClaimVerifier:
    def __init__(
        self,
        all_supported: bool = True,
        verifier_healthy: bool = True,
        unsupported: list[str] | None = None,
    ) -> None:
        self.all_supported = all_supported
        self.verifier_healthy = verifier_healthy
        self.unsupported = list(unsupported or [])
        self.calls: list[tuple[str, list[str], bool]] = []

    def verify(
        self,
        draft: str,
        sources: list[str],
        allow_external_lookup: bool,
    ) -> tuple[bool, bool, list[str]]:
        self.calls.append((draft, list(sources), allow_external_lookup))
        return (self.all_supported, self.verifier_healthy, list(self.unsupported))


class ResponseGuardTest(unittest.TestCase):
    def _make_guard(
        self,
        responses: list[tuple[str, int, int]] | None = None,
        calc_ok: bool = True,
        all_supported: bool = True,
        verifier_healthy: bool = True,
        unsupported: list[str] | None = None,
        config: GuardConfig | None = None,
    ) -> tuple[ResponseGuard, FakeModelClient, FakeCalcRunner, FakeClaimVerifier]:
        client = FakeModelClient(responses or [("Concise answer.", 40, 20)])
        calc = FakeCalcRunner(should_succeed=calc_ok, fixed_value="42")
        verifier = FakeClaimVerifier(
            all_supported=all_supported,
            verifier_healthy=verifier_healthy,
            unsupported=unsupported,
        )
        guard = ResponseGuard(
            model_client=client,
            calc_runner=calc,
            claim_verifier=verifier,
            config=config or GuardConfig(),
        )
        return guard, client, calc, verifier

    def test_deterministic_arithmetic_routing(self) -> None:
        guard, client, calc, _ = self._make_guard()
        req = GuardRequest(request_id="req-math-1", prompt="6 * 7 = ?")

        outcome = guard.run(req)

        self.assertEqual(outcome.status, OutputStatus.OK)
        self.assertEqual(outcome.telemetry.route, RouteTier.DETERMINISTIC)
        self.assertEqual(outcome.output, "42")
        self.assertEqual(calc.expressions, ["6 * 7"])
        self.assertEqual(len(client.calls), 0)

    def test_cache_invalidates_when_context_spans_or_history_change(self) -> None:
        guard, client, _, _ = self._make_guard(
            responses=[
                ("First answer.", 50, 20),
                ("Second answer with new span.", 50, 20),
                ("Third answer with new history.", 50, 20),
            ]
        )

        req1 = GuardRequest(
            request_id="req-cache-1",
            prompt="Summarize the policy.",
            context_spans=["Span A: retention is 30 days."],
            history=[{"role": "user", "content": "Hi"}],
        )
        out1 = guard.run(req1)
        self.assertFalse(out1.telemetry.cache_hit)
        self.assertEqual(out1.output, "First answer.")

        # Identical spans and history -> exact cache hit
        req1_repeat = GuardRequest(
            request_id="req-cache-2",
            prompt="Summarize the policy.",
            context_spans=["Span A: retention is 30 days."],
            history=[{"role": "user", "content": "Hi"}],
        )
        out1_repeat = guard.run(req1_repeat)
        self.assertTrue(out1_repeat.telemetry.cache_hit)
        self.assertEqual(out1_repeat.telemetry.request_id, "req-cache-2")
        self.assertEqual(out1_repeat.output, "First answer.")

        # Changed context_spans -> cache miss
        req2 = GuardRequest(
            request_id="req-cache-3",
            prompt="Summarize the policy.",
            context_spans=["Span B: retention is 90 days."],
            history=[{"role": "user", "content": "Hi"}],
        )
        out2 = guard.run(req2)
        self.assertFalse(out2.telemetry.cache_hit)
        self.assertEqual(out2.output, "Second answer with new span.")

        # Changed history -> cache miss
        req3 = GuardRequest(
            request_id="req-cache-4",
            prompt="Summarize the policy.",
            context_spans=["Span B: retention is 90 days."],
            history=[{"role": "user", "content": "Different earlier turn"}],
        )
        out3 = guard.run(req3)
        self.assertFalse(out3.telemetry.cache_hit)
        self.assertEqual(out3.output, "Third answer with new history.")
        self.assertEqual(len(client.calls), 3)

    def test_max_cost_usd_cutoff_stops_retries_and_degrades(self) -> None:
        # First call uses 400 prompt + 200 completion = 600 tokens on SMALL_MODEL ($0.0002/1k) -> $0.00012.
        # Second call (retry after calc failure) pushes total above max_cost_usd=0.00015.
        config = GuardConfig(
            max_retries=2,
            cost_per_1k_tokens={
                RouteTier.DETERMINISTIC: 0.0,
                RouteTier.SMALL_MODEL: 0.0002,
                RouteTier.LARGE_MODEL: 0.0030,
            },
        )
        guard, client, _, _ = self._make_guard(
            responses=[
                ("CALC: bad_expr", 400, 200),
                ("Fallback answer.", 400, 200),
            ],
            calc_ok=False,
            config=config,
        )
        req = GuardRequest(
            request_id="req-cost-1",
            prompt="Compute something.",
            max_cost_usd=0.0001,
        )

        outcome = guard.run(req)

        self.assertEqual(outcome.status, OutputStatus.ABSTAINED)
        self.assertIn("calc_tool_failed", outcome.telemetry.notes)
        self.assertIn("cost_budget_exceeded", outcome.telemetry.notes)
        self.assertEqual(len(client.calls), 1)

    def test_abstained_vs_degraded_grounding_outcomes(self) -> None:
        # 1. Grounding required + unsupported claim -> ABSTAINED
        guard_abstain, _, _, _ = self._make_guard(
            responses=[("Unverified claim text.", 30, 15)],
            all_supported=False,
            verifier_healthy=True,
            unsupported=["Unverified claim text."],
        )
        req_abstain = GuardRequest(
            request_id="req-ground-1",
            prompt="What is the SLA?",
            requires_grounding=True,
            sources=["Doc 1"],
        )
        out_abstain = guard_abstain.run(req_abstain)
        self.assertEqual(out_abstain.status, OutputStatus.ABSTAINED)
        self.assertEqual(out_abstain.unsupported_claims, ["Unverified claim text."])
        self.assertIn("unsupported_claims_blocked", out_abstain.telemetry.notes)

        # 2. Grounding not forced, LARGE_MODEL route, unhealthy verifier -> DEGRADED
        guard_degraded, _, _, _ = self._make_guard(
            responses=[("Draft answer from large tier.", 30, 15)],
            all_supported=True,
            verifier_healthy=False,
        )
        long_prompt = "Explain the architecture in detail. " * 40
        req_degraded = GuardRequest(
            request_id="req-ground-2",
            prompt=long_prompt,
            requires_grounding=False,
        )
        out_degraded = guard_degraded.run(req_degraded)
        self.assertEqual(out_degraded.telemetry.route, RouteTier.LARGE_MODEL)
        self.assertEqual(out_degraded.status, OutputStatus.DEGRADED)
        self.assertIn("claim_verifier_degraded", out_degraded.telemetry.notes)


if __name__ == "__main__":
    unittest.main()
