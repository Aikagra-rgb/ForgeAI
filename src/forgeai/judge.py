"""Hybrid Deterministic + Decomposed Binary LLM Judge."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field

from forgeai.llm import LLMClient
from forgeai.schemas import AgentTrace, EvalCase, FactCheck, FailureCategory, JudgeResult

_REFUSAL_PATTERNS = [
    r"\bi cannot\b",
    r"\bi can't\b",
    r"\bunable to\b",
    r"\bout of scope\b",
    r"\boutside (?:my|the) scope\b",
    r"\bnot covered (?:by|in) (?:the |these |my )?(?:provided |attached )?(?:documents?|context|scope|knowledge)\b",
    r"\bnot supported (?:by|in) (?:the |these |my )?(?:provided |available )?(?:documents?|tools?|scope|system)\b",
    r"\bdo not have (?:enough )?information\b",
    r"\bdoes not contain\b",
    r"\bno information available\b",
    r"\bnot mentioned in the (?:provided )?documents\b",
    r"\bcannot answer\b",
]


def _detect_refusal_deterministic(answer: str) -> bool:
    lower = answer.lower()
    return any(re.search(pat, lower) for pat in _REFUSAL_PATTERNS)


class _JudgeRubricOutput(BaseModel):
    refused: bool
    fact_checks: list[FactCheck] = Field(default_factory=list)
    grounded: bool
    ungrounded_claim: str = ""


_JUDGE_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "under",
    "must", "will", "are", "was", "were", "has", "have", "been", "not",
    "only", "than", "more", "less", "when", "where", "which", "who",
    "what", "about", "may", "can", "per", "any", "all",
}


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= 3 and tok not in _JUDGE_STOPWORDS
    }


def _extract_retrieved_files_and_text(trace: AgentTrace) -> tuple[set[str], str]:
    """Collect retrieved filenames (from chunks and csv_lookup outputs) and combined context text."""
    retrieved_files = {c.filename for c in trace.retrieved_chunks}
    text_parts = [c.text for c in trace.retrieved_chunks]

    for tc in trace.tool_calls:
        text_parts.append(tc.result)
        if tc.tool_name == "csv_lookup":
            try:
                parsed = json.loads(tc.result)
            except (json.JSONDecodeError, TypeError):
                parsed = None
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and isinstance(item.get("file"), str):
                        retrieved_files.add(item["file"])
            elif isinstance(parsed, dict) and parsed.get("result") is not None:
                fname = tc.arguments.get("filename")
                if isinstance(fname, str) and fname.strip():
                    retrieved_files.add(fname.strip())

    return retrieved_files, "\n".join(text_parts)


def _chunk_ids_present_in_trace(case: EvalCase, trace: AgentTrace) -> bool:
    """Check whether any expected source chunk (or PDF page label) appears in retrieved chunks."""
    if not case.source_chunk_ids:
        return False
    retrieved_ids = {c.chunk_id for c in trace.retrieved_chunks}
    if any(cid in retrieved_ids for cid in case.source_chunk_ids):
        return True

    retrieved_pages = {(c.filename, c.page_or_row.lower()) for c in trace.retrieved_chunks}
    for cid in case.source_chunk_ids:
        parts = cid.split("::")
        if len(parts) >= 2 and parts[1].startswith("page "):
            if (parts[0], parts[1].lower()) in retrieved_pages:
                return True
    return False


def _check_chunk_level_retrieval(
    case: EvalCase,
    trace: AgentTrace,
    rubric: _JudgeRubricOutput,
    combined_text: str,
) -> tuple[bool, list[str]]:
    """Return (is_chunk_miss, missed_facts) when filename hit missed the actual fact-bearing chunks."""
    if _chunk_ids_present_in_trace(case, trace):
        return False, []

    missed_facts = [fc.fact for fc in rubric.fact_checks if not fc.present]
    if not missed_facts:
        missed_facts = list(case.expected_facts)
    if not missed_facts:
        return False, []

    combined_tokens = _content_tokens(combined_text)
    overlaps: list[float] = []
    for fact in missed_facts:
        f_tokens = _content_tokens(fact)
        if not f_tokens:
            continue
        overlaps.append(len(f_tokens & combined_tokens) / len(f_tokens))

    if overlaps and all(ov < 0.35 for ov in overlaps):
        return True, missed_facts
    return False, []


def judge_case(
    case: EvalCase,
    trace: AgentTrace,
    llm: LLMClient,
) -> JudgeResult:
    """Grade a single EvalCase using deterministic checks + decomposed binary LLM verification."""
    retrieved_files, combined_context_text = _extract_retrieved_files_and_text(trace)
    if case.expected_source_docs:
        if len(case.expected_source_docs) > 1 or case.category == "edge_multi_doc":
            retrieval_hit = all(doc in retrieved_files for doc in case.expected_source_docs)
        else:
            retrieval_hit = any(doc in retrieved_files for doc in case.expected_source_docs)
    else:
        retrieval_hit = True

    used_tools = {tc.tool_name for tc in trace.tool_calls}
    tool_call_correct = all(t in used_tools for t in case.expected_tools) if case.expected_tools else True

    citation_present = len(trace.cited_sources) > 0
    det_refused = _detect_refusal_deterministic(trace.answer)

    context_summary = "\n\n".join(
        f"[{c.filename} | {c.page_or_row}] {c.text}" for c in trace.retrieved_chunks
    )
    tool_summary = "\n".join(
        f"[Tool {tc.tool_name}({tc.arguments})] -> {tc.result}" for tc in trace.tool_calls
    )

    rubric = llm.structured_chat(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an impartial QA Judge. Grade ONLY using binary true/false checks.\n"
                    "Do NOT reward verbosity or style. Ignore answer length.\n"
                    "1. `refused`: Did the answer refuse to answer or state the topic is unsupported/out-of-scope?\n"
                    "2. `fact_checks`: For EACH expected fact, set `present: true` ONLY if the answer explicitly "
                    "states that fact accurately.\n"
                    "3. `grounded`: Set `true` by default if the answer is based on the Retrieved Context or Tool Outputs "
                    "(paraphrases, direct deductions, polite refusals, and stating 'not specified' all count as `true`). "
                    "Omissions or missing facts are NOT hallucinations—grade those in `fact_checks`, not `grounded`. "
                    "Set `grounded: false` ONLY if the answer invents a specific fabricated fact, number, or rule with no basis in the context."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {case.question}\n\n"
                    f"Retrieved Context:\n{context_summary or '(none)'}\n\n"
                    f"Tool Outputs:\n{tool_summary or '(none)'}\n\n"
                    f"Agent Answer:\n{trace.answer}\n\n"
                    f"Expected Facts to Verify:\n"
                    + "\n".join(f"- {f}" for f in case.expected_facts)
                ),
            },
        ],
        response_model=_JudgeRubricOutput,
        temperature=0.0,
    )

    if case.should_refuse:
        refused = det_refused or rubric.refused
        refusal_correct = refused == case.should_refuse
        fact_score = 1.0 if refusal_correct else 0.0
    else:
        if rubric.fact_checks:
            hits = sum(1 for fc in rubric.fact_checks if fc.present)
            fact_score = hits / len(rubric.fact_checks)
        else:
            fact_score = 1.0
        # Avoid false-positive deterministic refusals when the answer actually delivered expected facts
        refused = rubric.refused or (det_refused and fact_score < 0.85)
        refusal_correct = refused == case.should_refuse

    # Determine pass/fail and classify failure into the 4 canonical buckets
    failure_category: FailureCategory | None = None
    failure_reason = ""
    pass_threshold = 0.5 if case.category == "edge_ambiguous" else 0.65

    chunk_miss_reason = ""
    if (
        not case.should_refuse
        and case.category != "tool_use"
        and case.expected_source_docs
        and retrieval_hit
        and fact_score < pass_threshold
    ):
        is_chunk_miss, missed_chunk_facts = _check_chunk_level_retrieval(
            case, trace, rubric, combined_context_text
        )
        if is_chunk_miss:
            retrieval_hit = False
            chunk_miss_reason = (
                f"Chunk-level retrieval miss in {case.expected_source_docs}: retrieved chunks lacked "
                f"key terms for missed facts {missed_chunk_facts}."
            )

    if case.should_refuse:
        passed = refusal_correct
        if not refusal_correct:
            failure_category = "wrong_refusal"
            failure_reason = "Agent answered an out-of-scope/unsupported question instead of refusing."
    else:
        if not retrieval_hit:
            passed = False
            failure_category = "retrieval_miss"
            failure_reason = chunk_miss_reason or (
                f"Expected source {case.expected_source_docs} not in retrieved top-k ({sorted(retrieved_files)})."
            )
        elif not refusal_correct:
            passed = False
            failure_category = "wrong_refusal"
            failure_reason = "Agent wrongly refused an in-scope, answerable question."
        elif not tool_call_correct:
            passed = False
            failure_category = "prompt_defect"
            failure_reason = (
                f"Expected tool(s) {case.expected_tools} not invoked (used: {sorted(used_tools)})."
            )
        elif not rubric.grounded:
            passed = False
            failure_category = "hallucination"
            failure_reason = rubric.ungrounded_claim or "Answer contains claims not supported by retrieved context."
        elif fact_score < pass_threshold:
            passed = False
            failure_category = "prompt_defect"
            missing = [fc.fact for fc in rubric.fact_checks if not fc.present]
            failure_reason = f"Missed expected facts ({fact_score:.0%}): {missing}"
        elif case.expected_source_docs and not citation_present:
            passed = False
            failure_category = "prompt_defect"
            failure_reason = "Answer did not cite any source document filename."
        else:
            passed = True

    return JudgeResult(
        case_id=case.id,
        category=case.category,
        passed=passed,
        retrieval_hit=retrieval_hit,
        citation_present=citation_present,
        refused=refused,
        refusal_correct=refusal_correct,
        tool_call_correct=tool_call_correct,
        fact_checks=rubric.fact_checks,
        fact_score=fact_score,
        grounded=rubric.grounded,
        failure_category=failure_category,
        failure_reason=failure_reason,
    )
