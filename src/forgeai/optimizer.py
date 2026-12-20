"""Targeted Critic-Optimizer Loop (max 3 iterations) with budget enforcement."""

from __future__ import annotations

import inspect
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

from pydantic import BaseModel

from forgeai.ingestion import HybridRetriever, chunk_corpus
from forgeai.judge import judge_case
from forgeai.llm import BudgetExceededError, LLMClient, make_judge_client
from forgeai.runner import GenericAgentRunner
from forgeai.schemas import (
    AgentConfig,
    DocumentChunk,
    EvalCase,
    EvalSet,
    IterationDiff,
    IterationLog,
    JudgeResult,
    Scorecard,
)


class _PromptSectionPatch(BaseModel):
    updated_text: str
    reason: str


def evaluate_agent(
    config: AgentConfig,
    eval_set: EvalSet,
    docs_dir: str,
    llm: LLMClient,
    on_case: Optional[Callable[[int, int, str], None]] = None,
    max_workers: Optional[int] = None,
    chunks: Optional[list[DocumentChunk]] = None,
    retriever: Optional[HybridRetriever] = None,
) -> list[JudgeResult]:
    """Run GenericAgentRunner on every EvalCase and grade with the Hybrid Judge."""
    runner = GenericAgentRunner(
        config=config,
        docs_dir=docs_dir,
        llm=llm,
        chunks=chunks,
        retriever=retriever,
    )
    judge_llm = make_judge_client(llm)
    workers = max(1, max_workers if max_workers is not None else int(os.getenv("FORGEAI_CONCURRENCY", "1")))
    total = len(eval_set.cases)

    if workers <= 1 or total <= 1:
        results: list[JudgeResult] = []
        for idx, case in enumerate(eval_set.cases, start=1):
            if on_case is not None:
                on_case(idx, total, case.id)
            trace = runner.run(case.question)
            result = judge_case(case, trace, judge_llm)
            results.append(result)
        return results

    def _run_one(case: EvalCase) -> JudgeResult:
        trace = runner.run(case.question)
        return judge_case(case, trace, judge_llm)

    ordered: list[Optional[JudgeResult]] = [None] * total
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_meta = {
            pool.submit(_run_one, case): (idx, case.id)
            for idx, case in enumerate(eval_set.cases)
        }
        for fut in as_completed(future_to_meta):
            idx, case_id = future_to_meta[fut]
            ordered[idx] = fut.result()
            completed += 1
            if on_case is not None:
                on_case(completed, total, case_id)
    return [r for r in ordered if r is not None]


def _pass_rate(results: list[JudgeResult]) -> float:
    if not results:
        return 0.0
    return sum(1 for r in results if r.passed) / len(results)


def _mean_fact_score(results: list[JudgeResult]) -> float:
    if not results:
        return 0.0
    return sum(r.fact_score for r in results) / len(results)


def _split_train_holdout_ids(
    cases: list[EvalCase],
    holdout_fraction: float,
) -> tuple[set[str], set[str]]:
    """Create a deterministic stratified train/holdout split to guard against prompt overfitting."""
    if holdout_fraction <= 0.0 or len(cases) < 12:
        return {c.id for c in cases}, set()

    by_cat: dict[str, list[EvalCase]] = {}
    for case in cases:
        by_cat.setdefault(case.category, []).append(case)

    train_ids: set[str] = set()
    holdout_ids: set[str] = set()
    for cat_cases in by_cat.values():
        if len(cat_cases) < 3:
            train_ids.update(c.id for c in cat_cases)
            continue
        n_hold = max(1, min(len(cat_cases) - 1, round(len(cat_cases) * holdout_fraction)))
        step = max(1, len(cat_cases) // n_hold)
        picked = {cat_cases[i * step].id for i in range(n_hold) if i * step < len(cat_cases)}
        for c in cat_cases:
            if c.id in picked:
                holdout_ids.add(c.id)
            else:
                train_ids.add(c.id)
    return train_ids, holdout_ids


def _apply_targeted_patch(
    config: AgentConfig,
    dominant_category: str,
    failed_results: list[JudgeResult],
    eval_set: EvalSet,
    llm: LLMClient,
) -> tuple[AgentConfig, list[IterationDiff]]:
    """Mutate ONLY the targeted component for the dominant failure category."""
    updated = config.model_copy(deep=True)
    updated.version += 1
    diffs: list[IterationDiff] = []

    case_map = {c.id: c for c in eval_set.cases}
    examples_text = "\n".join(
        f"- [{r.case_id}] Q: {case_map[r.case_id].question} | Reason: {r.failure_reason}"
        for r in failed_results[:5]
        if r.case_id in case_map
    )

    if dominant_category == "retrieval_miss":
        before_cfg = updated.retrieval_config.model_dump_json()
        new_k = min(updated.retrieval_config.top_k + 2, 10)
        updated.retrieval_config.top_k = new_k
        updated.retrieval_config.retrieval_mode = "hybrid"
        if updated.retrieval_config.chunk_size < 700:
            updated.retrieval_config.chunk_size = min(updated.retrieval_config.chunk_size + 150, 900)
        after_cfg = updated.retrieval_config.model_dump_json()
        diffs.append(
            IterationDiff(
                component="retrieval_config",
                before=before_cfg,
                after=after_cfg,
                reason=f"Increased top_k to {new_k} and ensured hybrid retrieval to fix retrieval misses.",
            )
        )
        return updated, diffs

    section_map = {
        "hallucination": "guardrails",
        "wrong_refusal": "refusal_policy",
        "prompt_defect": "instructions",
    }
    target_section = section_map.get(dominant_category, "instructions")
    before_text = getattr(updated.system_prompt, target_section)

    patch = llm.structured_chat(
        messages=[
            {
                "role": "system",
                "content": (
                    f"You are ForgeAI's Critic-Optimizer. Patch ONLY the `{target_section}` section "
                    "of the system prompt to fix the listed failures. Keep it concise (no prompt bloat). "
                    "Your `updated_text` MUST meaningfully modify the current text; never return it unchanged."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Failure Category: {dominant_category}\n\n"
                    f"Current `{target_section}`:\n{before_text}\n\n"
                    f"Sample Failures:\n{examples_text}"
                ),
            },
        ],
        response_model=_PromptSectionPatch,
        temperature=0.1,
    )

    updated_text = patch.updated_text.strip()
    patch_reason = patch.reason
    if not updated_text or updated_text == before_text.strip():
        fallback_additions = {
            "wrong_refusal": (
                " Always answer in-scope questions directly whenever relevant facts appear in the retrieved "
                "documents or registered tools; refuse only genuinely out-of-scope or unsupported requests."
            ),
            "hallucination": (
                " Never invent numbers, dates, or policy rules not explicitly present in the retrieved context or tool outputs."
            ),
            "prompt_defect": (
                " Include every relevant numeric threshold, limit, and exception clause verbatim from the retrieved context."
            ),
        }
        addition = fallback_additions.get(
            dominant_category,
            " Address all aspects of the user's question directly using verbatim facts from the retrieved context.",
        )
        updated_text = (before_text.strip() + addition).strip()
        patch_reason = (
            f"Applied targeted `{dominant_category}` guardrail reinforcement because the optimizer returned an unchanged section."
        )

    setattr(updated.system_prompt, target_section, updated_text)
    diffs.append(
        IterationDiff(
            component=f"system_prompt.{target_section}",
            before=before_text,
            after=updated_text,
            reason=patch_reason,
        )
    )
    return updated, diffs


def run_optimization_loop(
    initial_config: AgentConfig,
    eval_set: EvalSet,
    docs_dir: str,
    llm: LLMClient,
    max_iterations: int = 3,
    target_pass_rate: float = 0.90,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    holdout_fraction: float = 0.2,
    max_workers: Optional[int] = None,
) -> tuple[AgentConfig, Scorecard]:
    """Run up to max_iterations of targeted critic-optimizer improvements with holdout guarding."""
    emit = progress_cb or (lambda pct, msg: None)
    train_ids, holdout_ids = _split_train_holdout_ids(eval_set.cases, holdout_fraction)
    supports_cached_index = "chunks" in inspect.signature(evaluate_agent).parameters
    index_cache: dict[tuple[int, int], tuple[Optional[list[DocumentChunk]], Optional[HybridRetriever]]] = {}

    def _get_index(cfg: AgentConfig) -> tuple[Optional[list[DocumentChunk]], Optional[HybridRetriever]]:
        if not supports_cached_index:
            return None, None
        key = (cfg.retrieval_config.chunk_size, cfg.retrieval_config.chunk_overlap)
        if key not in index_cache:
            try:
                loaded_chunks = chunk_corpus(docs_dir, chunk_size=key[0], chunk_overlap=key[1])
                index_cache[key] = (loaded_chunks, HybridRetriever(loaded_chunks))
            except Exception:
                index_cache[key] = (None, None)
        return index_cache[key]

    def _eval_cfg(
        cfg: AgentConfig,
        on_case: Callable[[int, int, str], None],
    ) -> list[JudgeResult]:
        if supports_cached_index:
            cached_chunks, cached_retriever = _get_index(cfg)
            return evaluate_agent(
                cfg,
                eval_set,
                docs_dir,
                llm,
                on_case=on_case,
                max_workers=max_workers,
                chunks=cached_chunks,
                retriever=cached_retriever,
            )
        return evaluate_agent(
            cfg,
            eval_set,
            docs_dir,
            llm,
            on_case=on_case,
            max_workers=max_workers,
        )

    current_config = initial_config
    current_results = _eval_cfg(
        current_config,
        on_case=lambda i, n, cid: emit(
            0.35 * (i / max(1, n)),
            f"Baseline evaluation: case {i}/{n} ({cid})",
        ),
    )
    initial_rate = _pass_rate(current_results)
    emit(0.38, f"Baseline evaluation finished: {initial_rate:.1%} pass rate")
    iterations: list[IterationLog] = []
    skipped_categories: set[str] = set()

    for it in range(1, max_iterations + 1):
        score_before = _pass_rate(current_results)
        passed_before = sum(1 for r in current_results if r.passed)
        failed = [r for r in current_results if not r.passed]

        if not failed or score_before >= target_pass_rate:
            break

        train_failed = [r for r in failed if r.case_id in train_ids]
        if not train_failed:
            break

        counts = Counter(r.failure_category or "prompt_defect" for r in train_failed)
        ranked_cats = [cat for cat, _ in counts.most_common() if cat not in skipped_categories]
        if not ranked_cats:
            break
        dominant_cat = ranked_cats[0]
        addressed_ids = [r.case_id for r in train_failed if (r.failure_category or "prompt_defect") == dominant_cat]

        t0 = time.perf_counter()
        tok_before = llm.budget.tokens_used
        slot_start = 0.38 + (it - 1) * (0.62 / max(1, max_iterations))
        slot_span = 0.62 / max(1, max_iterations)
        emit(slot_start, f"Iteration {it}/{max_iterations}: patching `{dominant_cat}` failures...")

        try:
            candidate_config, diffs = _apply_targeted_patch(
                current_config, dominant_cat, [r for r in train_failed if r.case_id in addressed_ids], eval_set, llm
            )
            candidate_results = _eval_cfg(
                candidate_config,
                on_case=lambda i, n, cid, _s=slot_start, _sp=slot_span, _it=it: emit(
                    _s + _sp * (0.15 + 0.85 * (i / max(1, n))),
                    f"Iteration {_it}/{max_iterations} re-evaluation: case {i}/{n} ({cid})",
                ),
            )
        except BudgetExceededError:
            break

        score_after = _pass_rate(candidate_results)
        passed_after = sum(1 for r in candidate_results if r.passed)
        mean_fact_before = _mean_fact_score(current_results)
        mean_fact_after = _mean_fact_score(candidate_results)
        tok_used = llm.budget.tokens_used - tok_before
        lat_ms = (time.perf_counter() - t0) * 1000.0

        holdout_before = _pass_rate([r for r in current_results if r.case_id in holdout_ids])
        holdout_after = _pass_rate([r for r in candidate_results if r.case_id in holdout_ids])
        holdout_regressed = bool(holdout_ids) and (holdout_after < holdout_before)

        improved = (not holdout_regressed) and (
            (score_after > score_before)
            or (score_after == score_before and mean_fact_after > mean_fact_before + 0.02)
        )

        # Roll back if the patch degraded performance, regressed holdout, or plateaued without gains
        if not improved:
            if holdout_regressed:
                rollback_reason = (
                    f"Rolled back patch because holdout pass rate dropped ({holdout_before:.1%} -> {holdout_after:.1%})."
                )
            elif score_after < score_before:
                rollback_reason = (
                    f"Rolled back patch because pass rate dropped ({score_before:.1%} -> {score_after:.1%})."
                )
            else:
                rollback_reason = (
                    f"Rolled back non-improving plateau patch ({score_before:.1%} -> {score_after:.1%}) "
                    f"to try next failure category."
                )
            diffs.append(
                IterationDiff(
                    component="rollback",
                    before=f"v{candidate_config.version}",
                    after=f"v{current_config.version}",
                    reason=rollback_reason,
                )
            )
            iterations.append(
                IterationLog(
                    iteration=it,
                    score_before=score_before,
                    score_after=score_before,
                    passed_before=passed_before,
                    passed_after=passed_before,
                    total_cases=len(eval_set.cases),
                    failure_breakdown=dict(counts),
                    addressed_case_ids=addressed_ids,
                    changes=diffs,
                    tokens_used=tok_used,
                    latency_ms=lat_ms,
                )
            )
            skipped_categories.add(dominant_cat)
            continue

        iterations.append(
            IterationLog(
                iteration=it,
                score_before=score_before,
                score_after=score_after,
                passed_before=passed_before,
                passed_after=passed_after,
                total_cases=len(eval_set.cases),
                failure_breakdown=dict(counts),
                addressed_case_ids=addressed_ids,
                changes=diffs,
                tokens_used=tok_used,
                latency_ms=lat_ms,
            )
        )
        current_config = candidate_config
        current_results = candidate_results

    final_rate = _pass_rate(current_results)
    passed_final = sum(1 for r in current_results if r.passed)
    scorecard = Scorecard(
        agent_name=current_config.agent_name,
        total_cases=len(eval_set.cases),
        initial_pass_rate=initial_rate,
        final_pass_rate=final_rate,
        passed_cases=passed_final,
        failed_cases=len(eval_set.cases) - passed_final,
        iterations=iterations,
        final_results=current_results,
        budget=llm.budget,
    )
    return current_config, scorecard
