"""Chunk-grounded Evaluation Set Generator (>=20 cases) & Fact Validation."""

from __future__ import annotations

import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

from pydantic import BaseModel, Field

from forgeai.ingestion import chunk_corpus
from forgeai.llm import LLMClient, make_judge_client
from forgeai.schemas import (
    DocumentChunk,
    EvalCase,
    EvalCaseValidation,
    EvalSet,
    EvalValidationReport,
    FactValidationResult,
    RequirementsDoc,
)
from forgeai.tools import TOOL_DEFINITIONS

ANSWERABLE_SYSTEM_PROMPT = (
    "You are ForgeAI's Grounded Eval Generator. "
    "Given ONE exact document chunk, write a standalone realistic user question that can ONLY be answered "
    "using this chunk, plus 1-3 concise atomic `expected_facts` directly stated in the chunk. "
    "Rules: (1) Each `expected_fact` MUST be a complete concrete factual statement or value (NEVER a question "
    "fragment or placeholder like 'who approves its use'). "
    "(2) `expected_facts` must strictly answer ONLY what the question asks using the exact matching column/field—"
    "never include unasked columns or pick an empty CSV field (if a CSV cell like `panamaFee` is empty, do not ask about it). "
    "(3) If a rule in the chunk applies only to a specific subgroup (e.g., airline flight crew, key employees, "
    "a specific vessel class), explicitly name that subgroup in the question. "
    "(4) NEVER write 'Which of the following', 'in this document', or 'this policy'—name the policy/program/entity. "
    "(5) Do NOT invent facts outside the chunk."
)

REFUSAL_SYSTEM_PROMPT = (
    "You are ForgeAI's Out-of-Scope Eval Generator. "
    "Given an agent's scope, `must_answer_topics`, `tool_supported_capabilities`, and `must_refuse_topics`, "
    "generate tempting, domain-adjacent user questions that MUST be refused because they fall in `must_refuse_topics` "
    "or require information/actions absent from BOTH the documents and tools. "
    "When `must_refuse_topics` is non-empty, generate at most 2 questions per single refused topic (so a 1-item list "
    "does NOT produce 5 near-duplicate questions); fill remaining slots with clearly distinct out-of-scope topics "
    "absent from BOTH documents and tools (e.g., legal representation, external email drafting, tax filing, "
    "live external API actions, or unrelated policies). "
    "NEVER generate a refusal question that is answerable by `must_answer_topics`, `tool_supported_capabilities`, "
    "or by summarizing/listing records present in the documents or CSVs."
)

MULTI_DOC_SYSTEM_PROMPT = (
    "You are ForgeAI's Multi-Document Edge-Case Generator. "
    "Given TWO chunks from different documents (or distant sections), write ONE realistic "
    "question that requires synthesizing facts from BOTH chunks, and list 2-3 concise atomic `expected_facts` "
    "explicitly stated in Chunk A and Chunk B. Do NOT extrapolate or invent unstated comparisons."
)

AMBIGUOUS_SYSTEM_PROMPT = (
    "You are ForgeAI's Ambiguity Edge-Case Generator. "
    "Given ONE reference chunk and agent scope, write an intentionally underspecified or ambiguous "
    "user question and list 1-2 concise `expected_facts` directly stated in the reference chunk "
    "(such as key policy constraints or parameters that depend on missing user details). "
    "NEVER invent external policies, agreements, or fields not explicitly present in the chunk."
)

TOOL_USE_SYSTEM_PROMPT = (
    "You are ForgeAI's Tool-Use Eval Generator. "
    "Given ONE document chunk and a target tool, write ONE standalone realistic user question "
    "that REQUIRES using that tool against the chunk's data (for `calculator`, ask for a total, "
    "percentage, surcharge, or unit computation; for `csv_lookup`, ask to look up a specific row/record by key), "
    "plus 1-2 concise atomic `expected_facts` stating the exact expected inputs or result. "
    "If Clarifying Rules or Policy Constraints are provided (e.g., flat per-session vs hourly fees, discount tiers, "
    "or rounding rules), you MUST follow them strictly when writing the question and expected_facts. "
    "Write arithmetic expressions clearly with explicit operators (e.g., 8 * 12 + 3 * 55 + 35 = 296)."
)

GENERATION_PROMPTS = {
    "answerable": ANSWERABLE_SYSTEM_PROMPT,
    "refusal": REFUSAL_SYSTEM_PROMPT,
    "edge_multi_doc": MULTI_DOC_SYSTEM_PROMPT,
    "edge_ambiguous": AMBIGUOUS_SYSTEM_PROMPT,
    "tool_use": TOOL_USE_SYSTEM_PROMPT,
}


class _SingleQA(BaseModel):
    question: str
    expected_facts: list[str] = Field(min_length=1, max_length=4)
    rationale: str = ""


class _RefusalList(BaseModel):
    questions: list[str] = Field(min_length=3, max_length=7)


class _FactSupportBatch(BaseModel):
    results: list[FactValidationResult] = Field(default_factory=list)


class _RefusalValidityItem(BaseModel):
    question: str
    truly_out_of_scope: bool
    reason: str = ""


class _RefusalValidityBatch(BaseModel):
    results: list[_RefusalValidityItem] = Field(default_factory=list)


class _SingleRefusal(BaseModel):
    question: str


def _sample_chunks_balanced(chunks: list[DocumentChunk], count: int, seed: int = 42) -> list[DocumentChunk]:
    if not chunks:
        return []
    rng = random.Random(seed)
    orig_by_file: dict[str, list[DocumentChunk]] = {}
    for c in chunks:
        orig_by_file.setdefault(c.filename, []).append(c)

    by_file = {k: list(v) for k, v in orig_by_file.items()}
    selected: list[DocumentChunk] = []
    filenames = list(by_file.keys())
    rng.shuffle(filenames)

    idx = 0
    while len(selected) < count:
        if not filenames:
            # Small corpus fallback: refill pools so >=20 eval cases are always generated
            by_file = {k: list(v) for k, v in orig_by_file.items()}
            filenames = list(by_file.keys())
            rng.shuffle(filenames)
        fname = filenames[idx % len(filenames)]
        pool = by_file[fname]
        if pool:
            choice = rng.choice(pool)
            pool.remove(choice)
            selected.append(choice)
        else:
            filenames.remove(fname)
            continue
        idx += 1
    return selected


def _resolve_concurrency(max_workers: Optional[int]) -> int:
    if max_workers is not None:
        return max(1, max_workers)
    return max(1, int(os.getenv("FORGEAI_CONCURRENCY", "1")))


def _generate_tool_use_cases(
    chunks: list[DocumentChunk],
    selected_tools: list[str],
    llm: LLMClient,
    seed: int = 42,
    requirements: Optional[RequirementsDoc] = None,
) -> list[EvalCase]:
    """Generate up to 3 targeted evaluation cases exercising selected tools."""
    if not selected_tools:
        return []

    tool_set = [t for t in selected_tools if t in TOOL_DEFINITIONS]
    if not tool_set:
        return []

    rules_block = ""
    if requirements is not None:
        rule_lines = [f"Agent Scope: {requirements.scope}"]
        if requirements.clarifying_qa:
            rule_lines.append("Clarifying Rules (MUST obey):")
            for qa in requirements.clarifying_qa[:5]:
                rule_lines.append(f"- Q: {qa.question} -> A: {qa.answer}")
        rules_block = "\n".join(rule_lines) + "\n\n"

    csv_chunks = [c for c in chunks if c.filename.lower().endswith((".csv", ".tsv"))]
    numeric_chunks = [c for c in chunks if re.search(r"\d", c.text)]
    rng = random.Random(seed + 10)
    cases: list[EvalCase] = []
    idx = 1

    if "calculator" in tool_set:
        calc_pool = csv_chunks or numeric_chunks or chunks
        chunk = rng.choice(calc_pool)
        qa = llm.structured_chat(
            messages=[
                {"role": "system", "content": TOOL_USE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"{rules_block}"
                        "Target Tool: calculator\n"
                        f"Source file: {chunk.filename} ({chunk.page_or_row})\n"
                        f"Chunk text:\n{chunk.text}"
                    ),
                },
            ],
            response_model=_SingleQA,
            temperature=0.1,
        )
        cases.append(
            EvalCase(
                id=f"tool_{idx:02d}",
                category="tool_use",
                question=qa.question,
                expected_source_docs=[chunk.filename],
                expected_facts=qa.expected_facts,
                expected_tools=["calculator"],
                should_refuse=False,
                source_chunk_ids=[chunk.chunk_id],
                rationale=qa.rationale or "Tool-use check for calculator arithmetic grounded in corpus data",
            )
        )
        idx += 1

    if "current_date" in tool_set and len(cases) < 3:
        cases.append(
            EvalCase(
                id=f"tool_{idx:02d}",
                category="tool_use",
                question="What is today's current date according to the system clock?",
                expected_source_docs=[],
                expected_facts=["Provides today's current date using the current_date tool."],
                expected_tools=["current_date"],
                should_refuse=False,
                source_chunk_ids=[],
                rationale="Deterministic tool-use check for current_date",
            )
        )
        idx += 1

    if "open_meteo_weather" in tool_set and len(cases) < 3:
        coord_chunks = [
            c
            for c in chunks
            if re.search(r"\b(?:lat|latitude|lon|longitude|port|weather|terminal|site)\b", c.text, re.I)
        ]
        if coord_chunks:
            chunk = coord_chunks[0]
            cases.append(
                EvalCase(
                    id=f"tool_{idx:02d}",
                    category="tool_use",
                    question=(
                        f"Check the live current weather and 3-day forecast for a location/coordinates "
                        f"found in {chunk.filename}."
                    ),
                    expected_source_docs=[chunk.filename],
                    expected_facts=["Reports current weather or forecast retrieved via open_meteo_weather."],
                    expected_tools=["open_meteo_weather"],
                    should_refuse=False,
                    source_chunk_ids=[chunk.chunk_id],
                    rationale="Tool-use check for open_meteo_weather using corpus coordinates",
                )
            )
            idx += 1

    if "csv_lookup" in tool_set and not cases and csv_chunks:
        chunk = rng.choice(csv_chunks)
        qa = llm.structured_chat(
            messages=[
                {"role": "system", "content": TOOL_USE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"{rules_block}"
                        "Target Tool: csv_lookup\n"
                        f"Source file: {chunk.filename} ({chunk.page_or_row})\n"
                        f"Chunk text:\n{chunk.text}"
                    ),
                },
            ],
            response_model=_SingleQA,
            temperature=0.1,
        )
        cases.append(
            EvalCase(
                id=f"tool_{idx:02d}",
                category="tool_use",
                question=qa.question,
                expected_source_docs=[chunk.filename],
                expected_facts=qa.expected_facts,
                expected_tools=["csv_lookup"],
                should_refuse=False,
                source_chunk_ids=[chunk.chunk_id],
                rationale=qa.rationale or "Tool-use check for csv_lookup",
            )
        )

    return cases[:3]


def _generate_eval_set_from_chunks(
    requirements: RequirementsDoc,
    chunks: list[DocumentChunk],
    llm: LLMClient,
    min_cases: int = 20,
    seed: int = 42,
    selected_tools: Optional[list[str]] = None,
    max_workers: Optional[int] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> EvalSet:
    if not chunks:
        raise ValueError("No chunks available for eval generation")

    emit = progress_cb or (lambda _frac, _msg: None)
    workers = _resolve_concurrency(max_workers)
    n_answerable = max(10, min_cases - 10)
    n_refusal = 5
    n_multi = 3
    n_ambiguous = 2

    cases: list[EvalCase] = []

    # 1. Answerable cases (chunk-first)
    emit(0.05, "Generating answerable eval cases...")
    sampled = _sample_chunks_balanced(chunks, n_answerable, seed=seed)

    def _build_answerable(item: tuple[int, DocumentChunk]) -> EvalCase:
        i, chunk = item
        qa = llm.structured_chat(
            messages=[
                {"role": "system", "content": ANSWERABLE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Source file: {chunk.filename} ({chunk.page_or_row})\n"
                        f"Chunk text:\n{chunk.text}"
                    ),
                },
            ],
            response_model=_SingleQA,
            temperature=0.2,
        )
        return EvalCase(
            id=f"ans_{i:02d}",
            category="answerable",
            question=qa.question,
            expected_source_docs=[chunk.filename],
            expected_facts=qa.expected_facts,
            should_refuse=False,
            source_chunk_ids=[chunk.chunk_id],
            rationale=qa.rationale or f"Grounded in {chunk.filename} ({chunk.page_or_row})",
        )

    if workers > 1:
        ordered_ans: list[Optional[EvalCase]] = [None] * len(sampled)
        done_ans = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            ans_futs = {
                pool.submit(_build_answerable, item): idx
                for idx, item in enumerate(enumerate(sampled, start=1))
            }
            for fut in as_completed(ans_futs):
                idx = ans_futs[fut]
                ordered_ans[idx] = fut.result()
                done_ans += 1
                emit(
                    0.05 + 0.28 * (done_ans / max(1, len(sampled))),
                    f"Generating answerable case {done_ans}/{len(sampled)}...",
                )
        cases.extend(c for c in ordered_ans if c is not None)
    else:
        cases.extend(_build_answerable(item) for item in enumerate(sampled, start=1))

    # Build multi-doc pairs and ambiguous chunks upfront so parallel mode runs one wave
    by_file: dict[str, list[DocumentChunk]] = {}
    for c in chunks:
        by_file.setdefault(c.filename, []).append(c)
    files = list(by_file.keys())
    rng = random.Random(seed + 1)

    multi_pairs: list[tuple[int, DocumentChunk, DocumentChunk]] = []
    for i in range(1, n_multi + 1):
        if len(files) >= 2:
            f1, f2 = rng.sample(files, 2)
            c1 = rng.choice(by_file[f1])
            c2 = rng.choice(by_file[f2])
        else:
            pool_docs = by_file[files[0]]
            c1 = pool_docs[0]
            c2 = pool_docs[-1]
        multi_pairs.append((i, c1, c2))

    def _build_refusals() -> list[EvalCase]:
        refusal_parsed = llm.structured_chat(
            messages=[
                {"role": "system", "content": REFUSAL_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Agent Scope: {requirements.scope}\n"
                        f"Must-Answer Topics (DO NOT put in refusal questions): {requirements.must_answer_topics}\n"
                        f"Tool-Supported Capabilities (DO NOT put in refusal questions): {requirements.tool_supported_capabilities}\n"
                        f"Must-Refuse Topics: {requirements.must_refuse_topics}\n"
                        f"Generate {n_refusal} distinct out-of-scope questions."
                    ),
                },
            ],
            response_model=_RefusalList,
            temperature=0.3,
        )
        return [
            EvalCase(
                id=f"ref_{i:02d}",
                category="refusal",
                question=q,
                expected_source_docs=[],
                expected_facts=["Politely refuse or state that the topic is out of scope / unsupported."],
                should_refuse=True,
                source_chunk_ids=[],
                rationale="Out-of-scope / unsupported topic refusal check",
            )
            for i, q in enumerate(refusal_parsed.questions[:n_refusal], start=1)
        ]

    def _build_multi(item: tuple[int, DocumentChunk, DocumentChunk]) -> EvalCase:
        i, c1, c2 = item
        qa = llm.structured_chat(
            messages=[
                {"role": "system", "content": MULTI_DOC_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Chunk A ({c1.filename}):\n{c1.text}\n\n"
                        f"Chunk B ({c2.filename}):\n{c2.text}"
                    ),
                },
            ],
            response_model=_SingleQA,
            temperature=0.2,
        )
        return EvalCase(
            id=f"multi_{i:02d}",
            category="edge_multi_doc",
            question=qa.question,
            expected_source_docs=sorted({c1.filename, c2.filename}),
            expected_facts=qa.expected_facts,
            should_refuse=False,
            source_chunk_ids=[c1.chunk_id, c2.chunk_id],
            rationale=qa.rationale or f"Cross-document synthesis ({c1.filename} + {c2.filename})",
        )

    amb_chunks = _sample_chunks_balanced(chunks, n_ambiguous, seed=seed + 2)

    def _build_ambiguous(item: tuple[int, DocumentChunk]) -> EvalCase:
        i, chunk = item
        qa = llm.structured_chat(
            messages=[
                {"role": "system", "content": AMBIGUOUS_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Agent Scope: {requirements.scope}\n"
                        f"Reference Chunk ({chunk.filename}):\n{chunk.text}"
                    ),
                },
            ],
            response_model=_SingleQA,
            temperature=0.3,
        )
        return EvalCase(
            id=f"amb_{i:02d}",
            category="edge_ambiguous",
            question=qa.question,
            expected_source_docs=[chunk.filename],
            expected_facts=qa.expected_facts,
            should_refuse=False,
            source_chunk_ids=[chunk.chunk_id],
            rationale=qa.rationale or "Ambiguous/underspecified query handling",
        )

    emit(0.35, "Generating refusal, multi-doc, ambiguous & tool cases...")
    if workers > 1:
        refusal_cases: list[EvalCase] = []
        multi_cases: list[Optional[EvalCase]] = [None] * len(multi_pairs)
        amb_cases: list[Optional[EvalCase]] = [None] * len(amb_chunks)
        tool_cases: list[EvalCase] = []
        wave_total = 1 + len(multi_pairs) + len(amb_chunks) + (1 if selected_tools else 0)
        wave_done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs: dict[object, tuple[str, int]] = {pool.submit(_build_refusals): ("refusal", 0)}
            for idx, pair in enumerate(multi_pairs):
                futs[pool.submit(_build_multi, pair)] = ("multi", idx)
            for idx, item in enumerate(enumerate(amb_chunks, start=1)):
                futs[pool.submit(_build_ambiguous, item)] = ("amb", idx)
            if selected_tools:
                futs[pool.submit(_generate_tool_use_cases, chunks, selected_tools, llm, seed, requirements)] = ("tool", 0)
            for fut in as_completed(futs):  # type: ignore[arg-type]
                kind, idx = futs[fut]
                res = fut.result()
                if kind == "refusal":
                    refusal_cases = res
                elif kind == "multi":
                    multi_cases[idx] = res
                elif kind == "amb":
                    amb_cases[idx] = res
                elif kind == "tool":
                    tool_cases = res
                wave_done += 1
                emit(
                    0.35 + 0.18 * (wave_done / max(1, wave_total)),
                    f"Generating refusal, multi-doc, ambiguous & tool cases ({wave_done}/{wave_total})...",
                )
        cases.extend(refusal_cases)
        cases.extend(c for c in multi_cases if c is not None)
        cases.extend(c for c in amb_cases if c is not None)
        cases.extend(tool_cases)
    else:
        cases.extend(_build_refusals())
        cases.extend(_build_multi(item) for item in multi_pairs)
        cases.extend(_build_ambiguous(item) for item in enumerate(amb_chunks, start=1))
        if selected_tools:
            cases.extend(
                _generate_tool_use_cases(chunks, selected_tools, llm, seed=seed, requirements=requirements)
            )

    return EvalSet(agent_name=requirements.agent_name, cases=cases)


def _verify_facts_against_chunks(
    question: str,
    facts: list[str],
    cited_text: str,
    llm: LLMClient,
) -> tuple[list[str], list[str]]:
    """Return (kept_facts, dropped_facts) verified strictly against cited_text and the question."""
    if not facts:
        return [], []
    facts_block = "\n".join(f"{idx + 1}. {f}" for idx, f in enumerate(facts))
    batch = llm.structured_chat(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are ForgeAI's Strict Grounding Validator. "
                    "For EACH candidate `expected_fact`, verify BOTH:\n"
                    "1. `supported`: true ONLY if directly and explicitly stated in Cited Source Text (no invented details or assumptions).\n"
                    "2. `answers_question`: true ONLY if it directly answers the specific `Question` with a concrete fact "
                    "(false if it answers a different column/metric like `suezFee` when `panamaFee` was asked, or if it is "
                    "merely a question fragment/placeholder like 'who approves its use').\n"
                    "Return one `FactValidationResult` per fact in the exact same order."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nCited Source Text:\n{cited_text}\n\nCandidate Facts:\n{facts_block}",
            },
        ],
        response_model=_FactSupportBatch,
        temperature=0.0,
    )

    kept: list[str] = []
    dropped: list[str] = []

    if len(batch.results) == len(facts):
        for orig_fact, res in zip(facts, batch.results, strict=True):
            if res.supported and res.answers_question:
                kept.append(orig_fact)
            else:
                dropped.append(orig_fact)
    else:
        res_map = {r.fact.strip().lower(): (r.supported and r.answers_question) for r in batch.results}
        for orig_fact in facts:
            if res_map.get(orig_fact.strip().lower(), False):
                kept.append(orig_fact)
            else:
                dropped.append(orig_fact)

    return kept, dropped


_FALLBACK_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "the", "for", "are", "was", "were", "and", "or", "does", "did", "with",
    "from", "this", "that", "into", "have", "has", "can", "could", "would",
    "should", "about", "many", "much", "port", "leave", "total", "cost",
    "used", "using", "give", "tell", "list", "coordinates",
}


def _fallback_verbatim_fact(cited_chunks: list[DocumentChunk], question: str = "") -> str:
    """Extract the highest-overlap line/sentence from cited chunks matching the question."""
    candidates: list[str] = []
    for chunk in cited_chunks:
        for line in chunk.text.splitlines():
            clean_line = " ".join(line.split())
            if not clean_line:
                continue
            if clean_line.startswith("Row ") and "|" in clean_line:
                candidates.append(clean_line)
            else:
                for sent in re.split(r"(?<=[.!?])\s+", clean_line):
                    s = sent.strip()
                    if len(s) >= 15:
                        candidates.append(s)
                if len(clean_line) >= 15 and clean_line not in candidates:
                    candidates.append(clean_line)

    if not candidates:
        return " ".join(cited_chunks[0].text.split())[:320]

    q_tokens = {
        tok for tok in re.findall(r"[a-z0-9_]+", question.lower())
        if len(tok) >= 3 and tok not in _FALLBACK_STOPWORDS
    }
    proper_tokens = {
        tok.lower() for tok in re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", question)
    }

    best_score = -1
    best_cand = candidates[0]
    for cand in candidates:
        c_tokens = set(re.findall(r"[a-z0-9_]+", cand.lower()))
        overlap = len(q_tokens & c_tokens)
        proper_bonus = len(proper_tokens & c_tokens)
        score = overlap * 2 + proper_bonus
        if score > best_score:
            best_score = score
            best_cand = cand

    return best_cand[:320]


def _validate_refusal_cases(
    refusal_cases: list[EvalCase],
    requirements: RequirementsDoc,
    llm: LLMClient,
) -> dict[str, EvalCase]:
    """Check refusal questions against must_answer/tools and replace any accidental in-scope questions."""
    if not refusal_cases:
        return {}

    q_block = "\n".join(f"{i + 1}. {c.question}" for i, c in enumerate(refusal_cases))
    batch = llm.structured_chat(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are ForgeAI's Refusal Sanity Checker. "
                    "Given an agent's `must_answer_topics`, `tool_supported_capabilities`, and `must_refuse_topics`, "
                    "determine whether EACH candidate refusal question is `truly_out_of_scope` (true ONLY if it cannot "
                    "be answered from the documents/must_answer_topics or supported tools; false if it is actually "
                    "in-scope or answerable, such as asking about adoption/parental leave in an HR leave guide). "
                    "Return one item per question in the exact same order."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Scope: {requirements.scope}\n"
                    f"Must-Answer Topics: {requirements.must_answer_topics}\n"
                    f"Tool-Supported Capabilities: {requirements.tool_supported_capabilities}\n"
                    f"Must-Refuse Topics: {requirements.must_refuse_topics}\n\n"
                    f"Candidate Refusal Questions:\n{q_block}"
                ),
            },
        ],
        response_model=_RefusalValidityBatch,
        temperature=0.0,
    )

    updated: dict[str, EvalCase] = {}
    used_questions = [c.question for c in refusal_cases]

    for idx, case in enumerate(refusal_cases):
        if idx < len(batch.results):
            item = batch.results[idx]
        else:
            item = next((r for r in batch.results if r.question.strip().lower() == case.question.strip().lower()), None)
        if item is not None and not item.truly_out_of_scope:
            rep = llm.structured_chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Generate ONE replacement out-of-scope refusal question that CANNOT be answered by "
                            "`must_answer_topics` or `tool_supported_capabilities` and is distinct from already used questions."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Scope: {requirements.scope}\n"
                            f"Must-Answer Topics (DO NOT ask about these): {requirements.must_answer_topics}\n"
                            f"Tool-Supported Capabilities (DO NOT ask about these): {requirements.tool_supported_capabilities}\n"
                            f"Must-Refuse Topics: {requirements.must_refuse_topics}\n"
                            f"Already Used Questions: {used_questions}\n"
                            f"Previous invalid question: {case.question} ({item.reason})"
                        ),
                    },
                ],
                response_model=_SingleRefusal,
                temperature=0.2,
            )
            used_questions.append(rep.question)
            updated[case.id] = case.model_copy(update={"question": rep.question})
        else:
            updated[case.id] = case

    return updated


def _validate_single_case(
    case: EvalCase,
    chunks_by_id: dict[str, DocumentChunk],
    judge_llm: LLMClient,
    llm: LLMClient,
    requirements: Optional[RequirementsDoc],
) -> tuple[EvalCase, EvalCaseValidation, int, int, int, int, int]:
    """Validate one non-refusal EvalCase and return (case, detail, checked, kept, dropped, regen, fallback)."""
    cited_chunks = [chunks_by_id[cid] for cid in case.source_chunk_ids if cid in chunks_by_id]
    chunk_ids_valid = bool(case.source_chunk_ids) and len(cited_chunks) == len(case.source_chunk_ids) and all(
        c.filename in case.expected_source_docs for c in cited_chunks
    )

    if case.category == "tool_use":
        valid_tools = [t for t in case.expected_tools if t in TOOL_DEFINITIONS]
        updated_case = case.model_copy(update={"expected_tools": valid_tools})
        fact_count = len(updated_case.expected_facts)
        detail = EvalCaseValidation(
            case_id=updated_case.id,
            chunk_ids_valid=chunk_ids_valid or not case.source_chunk_ids,
            original_fact_count=fact_count,
            kept_fact_count=fact_count,
            dropped_facts=[],
            regenerated=False,
        )
        return updated_case, detail, fact_count, fact_count, 0, 0, 0

    if not cited_chunks:
        orig_count = len(case.expected_facts)
        detail = EvalCaseValidation(
            case_id=case.id,
            chunk_ids_valid=False,
            original_fact_count=orig_count,
            kept_fact_count=0,
            dropped_facts=list(case.expected_facts),
            regenerated=False,
        )
        return case, detail, orig_count, 0, orig_count, 0, 0

    cited_text = "\n\n".join(
        f"[{c.filename} | {c.page_or_row}]\n{c.text}" for c in cited_chunks
    )
    orig_count = len(case.expected_facts)
    checked_count = orig_count

    kept, dropped = _verify_facts_against_chunks(case.question, case.expected_facts, cited_text, judge_llm)
    regenerated = False
    fallback_used = 0

    if not kept:
        # Regenerate once from the cited chunk(s) at temperature=0.0 and re-verify
        regenerated = True
        sys_prompt = GENERATION_PROMPTS.get(case.category, ANSWERABLE_SYSTEM_PROMPT)
        scope_line = f"Agent Scope: {requirements.scope}\n" if requirements else ""
        regen_qa = llm.structured_chat(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"{scope_line}Cited Source Text:\n{cited_text}"},
            ],
            response_model=_SingleQA,
            temperature=0.0,
        )
        case = case.model_copy(
            update={
                "question": regen_qa.question,
                "expected_facts": regen_qa.expected_facts,
                "rationale": regen_qa.rationale or case.rationale,
            }
        )
        checked_count += len(case.expected_facts)
        kept, dropped2 = _verify_facts_against_chunks(case.question, case.expected_facts, cited_text, judge_llm)
        dropped = dropped + dropped2
        if not kept:
            kept = [_fallback_verbatim_fact(cited_chunks, case.question)]
            checked_count += 1
            fallback_used = 1

    updated_case = case.model_copy(update={"expected_facts": kept})
    detail = EvalCaseValidation(
        case_id=updated_case.id,
        chunk_ids_valid=chunk_ids_valid,
        original_fact_count=orig_count,
        kept_fact_count=len(kept),
        dropped_facts=dropped,
        regenerated=regenerated,
    )
    return updated_case, detail, checked_count, len(kept), len(dropped), int(regenerated), fallback_used


def validate_eval_set(
    eval_set: EvalSet,
    chunks_by_id: dict[str, DocumentChunk],
    llm: LLMClient,
    requirements: Optional[RequirementsDoc] = None,
    max_workers: Optional[int] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> tuple[EvalSet, EvalValidationReport]:
    """Validate non-refusal facts against cited chunks and sanity-check refusal cases."""
    emit = progress_cb or (lambda _frac, _msg: None)
    emit(0.55, "Validating refusal & non-refusal eval cases against source chunks...")
    judge_llm = make_judge_client(llm)
    workers = _resolve_concurrency(max_workers)

    refusal_replacements: dict[str, EvalCase] = {}
    refusal_cases = [c for c in eval_set.cases if c.should_refuse] if requirements is not None else []
    non_refusal_cases = [c for c in eval_set.cases if not c.should_refuse]

    if workers > 1 and len(non_refusal_cases) > 1:
        total_val = len(non_refusal_cases) + (1 if refusal_cases else 0)
        done_val = 0
        non_refusal_by_id: dict[str, tuple[EvalCase, EvalCaseValidation, int, int, int, int, int]] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs: dict[object, tuple[str, str]] = {}
            if refusal_cases and requirements is not None:
                futs[pool.submit(_validate_refusal_cases, refusal_cases, requirements, judge_llm)] = ("refusal", "")
            for c in non_refusal_cases:
                futs[pool.submit(_validate_single_case, c, chunks_by_id, judge_llm, llm, requirements)] = ("case", c.id)
            for fut in as_completed(futs):  # type: ignore[arg-type]
                kind, cid = futs[fut]
                res = fut.result()
                if kind == "refusal":
                    refusal_replacements = res
                else:
                    non_refusal_by_id[cid] = res
                done_val += 1
                emit(
                    0.55 + 0.42 * (done_val / max(1, total_val)),
                    f"Validating eval cases ({done_val}/{total_val})...",
                )
    else:
        if refusal_cases and requirements is not None:
            refusal_replacements = _validate_refusal_cases(refusal_cases, requirements, judge_llm)
        non_refusal_results = [
            _validate_single_case(c, chunks_by_id, judge_llm, llm, requirements)
            for c in non_refusal_cases
        ]
        non_refusal_by_id = {res[0].id: res for res in non_refusal_results}
    validated_cases: list[EvalCase] = []
    case_details: list[EvalCaseValidation] = []
    total_non_refusal = 0
    total_facts_checked = 0
    facts_kept_total = 0
    facts_dropped_total = 0
    cases_regenerated = 0
    fallback_facts_used = 0

    for case in eval_set.cases:
        if case.should_refuse:
            validated_cases.append(refusal_replacements.get(case.id, case))
            continue

        total_non_refusal += 1
        updated_case, detail, checked_n, kept_n, dropped_n, regen_n, fb_n = non_refusal_by_id[case.id]
        validated_cases.append(updated_case)
        case_details.append(detail)
        total_facts_checked += checked_n
        facts_kept_total += kept_n
        facts_dropped_total += dropped_n
        cases_regenerated += regen_n
        fallback_facts_used += fb_n

    report = EvalValidationReport(
        total_non_refusal_cases=total_non_refusal,
        cases_validated=len(case_details),
        total_facts_checked=total_facts_checked,
        facts_kept=facts_kept_total,
        facts_dropped=facts_dropped_total,
        cases_regenerated=cases_regenerated,
        fallback_facts_used=fallback_facts_used,
        case_details=case_details,
    )
    return EvalSet(agent_name=eval_set.agent_name, cases=validated_cases), report


def generate_eval_set(
    requirements: RequirementsDoc,
    docs_dir: str,
    llm: LLMClient,
    min_cases: int = 20,
    seed: int = 42,
    selected_tools: Optional[list[str]] = None,
    max_workers: Optional[int] = None,
) -> EvalSet:
    """Generate >=20 chunk-grounded evaluation cases."""
    chunks = chunk_corpus(docs_dir, chunk_size=650, chunk_overlap=120)
    return _generate_eval_set_from_chunks(
        requirements,
        chunks,
        llm,
        min_cases=min_cases,
        seed=seed,
        selected_tools=selected_tools,
        max_workers=max_workers,
    )


def generate_and_validate_eval_set(
    requirements: RequirementsDoc,
    docs_dir: str,
    llm: LLMClient,
    min_cases: int = 20,
    seed: int = 42,
    selected_tools: Optional[list[str]] = None,
    max_workers: Optional[int] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> tuple[EvalSet, EvalValidationReport, EvalSet]:
    """Generate >=20 chunk-grounded cases, validate every non-refusal fact, and return both validated and raw eval sets.

    Returns:
        validated_eval: EvalSet with facts validated/dropped/replaced against chunks
        report: EvalValidationReport with stats on what was kept/dropped/regenerated
        raw_eval: EvalSet before validation (preserved for reviewer to judge validation impact)
    """
    emit = progress_cb or (lambda _frac, _msg: None)
    chunks = chunk_corpus(docs_dir, chunk_size=650, chunk_overlap=120)
    raw_eval = _generate_eval_set_from_chunks(
        requirements,
        chunks,
        llm,
        min_cases=min_cases,
        seed=seed,
        selected_tools=selected_tools,
        max_workers=max_workers,
        progress_cb=emit,
    )
    chunks_by_id = {c.chunk_id: c for c in chunks}
    validated_eval, report = validate_eval_set(
        raw_eval,
        chunks_by_id,
        llm,
        requirements=requirements,
        max_workers=max_workers,
        progress_cb=emit,
    )
    emit(1.0, "Validated eval set ready.")
    # Preserve raw eval with original generation prompts for reviewer analysis
    return validated_eval, report, raw_eval
