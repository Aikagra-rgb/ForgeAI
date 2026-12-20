"""Deterministic unit tests for ForgeAI core modules."""

from __future__ import annotations

from pathlib import Path

from forgeai.eval_gen import _fallback_verbatim_fact
from forgeai.ingestion import HybridRetriever, chunk_corpus, profile_corpus
from forgeai.interviewer import _reconcile_tool_capabilities
from forgeai.judge import _detect_refusal_deterministic
from forgeai.llm import _extract_json_block
from forgeai.schemas import DocumentChunk, RequirementsDoc, UnsupportedGap
from forgeai.tools import execute_tool, format_tool_catalog, get_openai_tools


def test_calculator_tool() -> None:
    assert execute_tool("calculator", {"expression": "(120 * 4) + 20"}) == "500"
    assert "error" in execute_tool("calculator", {"expression": "__import__('os').system('echo hi')"}).lower()


def test_current_date_tool() -> None:
    res = execute_tool("current_date", {})
    assert "local_date" in res and "utc_iso" in res


def test_csv_lookup_tool(tmp_path: Path) -> None:
    csv_file = tmp_path / "spares.csv"
    csv_file.write_text("part_no,name,price_usd\nSP-101,Fuel Filter,45\nSP-202,Oil Pump,320\n", encoding="utf-8")
    res = execute_tool("csv_lookup", {"query": "Fuel Filter"}, docs_dir=str(tmp_path))
    assert "SP-101" in res
    assert "45" in res


def test_get_openai_tools_filters_strictly() -> None:
    tools = get_openai_tools(["calculator"])
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "calculator"


def test_ingestion_and_hybrid_retriever(tmp_path: Path) -> None:
    (tmp_path / "leave.md").write_text(
        "# Annual Leave Policy\nShore staff receive 24 days of paid annual leave per year.",
        encoding="utf-8",
    )
    (tmp_path / "travel.txt").write_text(
        "Business Travel\nEconomy class flights are approved for trips under 6 hours.",
        encoding="utf-8",
    )
    manifest = profile_corpus(str(tmp_path))
    assert manifest.total_files == 2

    chunks = chunk_corpus(str(tmp_path), chunk_size=300, chunk_overlap=40)
    assert len(chunks) >= 2

    retriever = HybridRetriever(chunks)
    hits = retriever.retrieve("How many days of paid annual leave do shore staff get?", top_k=1)
    assert hits[0].filename == "leave.md"


def test_json_extraction_and_refusal_detection() -> None:
    raw = "Here is the output:\n```json\n{\"a\": 1}\n```"
    assert _extract_json_block(raw) == '{"a": 1}'
    assert _detect_refusal_deterministic("I cannot answer this because it is outside my scope.")
    assert not _detect_refusal_deterministic("Shore staff receive 24 days of annual leave.")


def test_tsv_csv_delimiter_parsing() -> None:
    maritime_docs = Path("demos/maritime_ports/docs")
    manifest = profile_corpus(str(maritime_docs))
    docs_by_name = {d.filename: d for d in manifest.documents}

    assert len(docs_by_name["ports.csv"].csv_columns) == 12
    assert "UNLocode" in docs_by_name["ports.csv"].csv_columns
    assert "Latitude" in docs_by_name["ports.csv"].csv_columns
    assert len(docs_by_name["fleet_data.csv"].csv_columns) == 11
    assert "Vessel class" in docs_by_name["fleet_data.csv"].csv_columns

    lookup_raw = execute_tool("csv_lookup", {"query": "Aberdeen", "filename": "ports.csv"}, docs_dir=str(maritime_docs))
    assert '"UNLocode": "GBABD"' in lookup_raw
    assert '"Country": "United Kingdom"' in lookup_raw


def test_format_tool_catalog() -> None:
    catalog = format_tool_catalog()
    for tool_name in ("csv_lookup", "calculator", "open_meteo_weather", "current_date"):
        assert tool_name in catalog


def test_reconcile_tool_capabilities_dedupes_and_filters() -> None:
    manifest = profile_corpus("demos/maritime_ports/docs")
    req = RequirementsDoc(
        brief="Look up ports and vessel classes, calculate fees, check weather, and submit Jira tickets.",
        agent_name="TestAgent",
        scope="Test scope",
        audience="Planners",
        tone="Concise",
        must_answer_topics=[
            "Look up port codes",
            "Handle requests to submit Jira purchase approval tickets",
        ],
        must_refuse_topics=[
            "Container fleet vessel classes/capacities",
            "Submitting Jira purchase approval tickets",
        ],
        tool_supported_capabilities=[
            "Answering policy questions from PDF",
            "Live weather lookup via open_meteo_weather",
        ],
        unsupported_gaps=[
            UnsupportedGap(
                requested_topic="Container fleet vessel classes/capacities",
                reason="Not found",
            ),
            UnsupportedGap(
                requested_topic="Submitting Jira purchase approval tickets",
                reason="No Jira tool available",
            ),
        ],
    )
    reconciled = _reconcile_tool_capabilities(req.brief, manifest, req)
    assert all("open_meteo_weather" in c or "calculator" in c or "csv_lookup" in c for c in reconciled.tool_supported_capabilities)
    assert not any("Answering policy" in c for c in reconciled.tool_supported_capabilities)
    assert not any("vessel" in g.requested_topic.lower() for g in reconciled.unsupported_gaps)
    assert any("jira" in g.requested_topic.lower() for g in reconciled.unsupported_gaps)
    assert not any("jira" in t.lower() for t in reconciled.must_answer_topics)
    assert "Look up port codes" in reconciled.must_answer_topics


def test_fallback_verbatim_fact_selects_matching_row() -> None:
    chunk = DocumentChunk(
        chunk_id="ports.csv::rows_415_420",
        filename="ports.csv",
        page_or_row="rows 415-420",
        text=(
            "Row 415: UNLocode: FRSNG | name: St Nazaire | Country: France | Longitude: 44.12 | Latitude: 4.36\n"
            "Row 416: UNLocode: TWTXG | name: Taichung | Country: Taiwan | Longitude: 120.51 | Latitude: 24.28\n"
            "Row 417: UNLocode: MXTAM | name: Tampico | Country: Mexico | Longitude: -97.85 | Latitude: 22.25"
        ),
    )
    fact = _fallback_verbatim_fact(
        [chunk],
        "What are the longitude and latitude coordinates for the port of Tampico in Mexico?",
    )
    assert "Tampico" in fact
    assert "MXTAM" in fact
    assert "St Nazaire" not in fact


def test_retriever_three_file_diversity() -> None:
    chunks = chunk_corpus("demos/maritime_ports/docs", chunk_size=700, chunk_overlap=100)
    retriever = HybridRetriever(chunks)
    hits = retriever.retrieve(
        "What is the total cost for a vessel with a container fleet of 1000 FEU to make a port call at Douala, "
        "considering a full container load and transfer costs?",
        top_k=5,
        mode="hybrid",
    )
    assert "ports.csv" in {c.filename for c in hits}
    assert any("douala" in c.text.lower() for c in hits)


def test_csv_lookup_wrong_column_fallback() -> None:
    res = execute_tool(
        "csv_lookup",
        {"query": "Aberdeen", "filename": "ports.csv", "column": "PortCallCostFixed"},
        docs_dir="demos/maritime_ports/docs",
    )
    assert "GBABD" in res
    assert "Aberdeen" in res



def test_extract_cited_sources_normalizes_chunks_and_lists():
    from forgeai.runner import _extract_cited_sources
    from forgeai.schemas import DocumentChunk

    retrieved = [
        DocumentChunk(chunk_id="c1", filename="expense_faq.txt", page_or_row="chunk 1", text="faq"),
        DocumentChunk(chunk_id="c2", filename="travel_policy.md", page_or_row="chunk 2", text="policy"),
    ]
    answer = (
        "Summary [Source: expense_faq.txt | chunk 1, travel_policy.md | chunk 2] "
        "and [Source: expense_faq.txt | chunk 2]."
    )
    assert _extract_cited_sources(answer, retrieved) == ["expense_faq.txt", "travel_policy.md"]



def test_refusal_detector_ignores_policy_not_covered_phrasing():
    # Policy rules saying an expense is "not covered under daily per-diem" are NOT agent refusals
    assert not _detect_refusal_deterministic(
        "Client dinners are not covered under the standard daily meal per-diem; they are billed under Client Entertainment."
    )
    assert _detect_refusal_deterministic(
        "This topic is not covered in the provided documents."
    )


def test_stratified_tournament_slice_covers_all_categories():
    from forgeai.pipeline import _select_stratified_tournament_slice
    from forgeai.schemas import EvalCase, EvalSet

    cases = (
        [EvalCase(id=f"ans_{i}", category="answerable", question=f"Q{i}", expected_facts=["f"]) for i in range(10)]
        + [EvalCase(id=f"ref_{i}", category="refusal", question=f"R{i}", should_refuse=True) for i in range(5)]
        + [EvalCase(id=f"multi_{i}", category="edge_multi_doc", question=f"M{i}", expected_facts=["f"]) for i in range(3)]
        + [EvalCase(id=f"amb_{i}", category="edge_ambiguous", question=f"A{i}", expected_facts=["f"]) for i in range(2)]
    )
    sliced = _select_stratified_tournament_slice(EvalSet(agent_name="Demo", cases=cases), limit=8)
    assert len(sliced.cases) == 8
    cats = {c.category for c in sliced.cases}
    assert cats == {"answerable", "refusal", "edge_multi_doc", "edge_ambiguous"}



def test_calculator_sanitizes_currency_and_guards_exponents():
    assert execute_tool("calculator", {"expression": "$2,500 * 0.67 + $18"}) == "1693"
    err = execute_tool("calculator", {"expression": "9 ** 99"})
    assert "error" in err.lower()


def test_csv_lookup_handles_punctuated_queries():
    maritime_docs = Path("demos/maritime_ports/docs")
    res = execute_tool("csv_lookup", {"query": "Aberdeen, United Kingdom?", "filename": "ports.csv"}, docs_dir=str(maritime_docs))
    assert "GBABD" in res


def test_regression_and_baseline_reports_classify_deltas():
    from forgeai.reporter import build_baseline_comparison_report, build_regression_report
    from forgeai.schemas import EvalCase, EvalSet, JudgeResult, RunBudget, Scorecard

    eval_set = EvalSet(
        agent_name="DemoAgent",
        cases=[
            EvalCase(id="c1", category="answerable", question="Q1?", expected_facts=["f1"]),
            EvalCase(id="c2", category="answerable", question="Q2?", expected_facts=["f2"]),
        ],
    )
    sc_base = Scorecard(
        agent_name="DemoAgent",
        total_cases=2,
        initial_pass_rate=0.5,
        final_pass_rate=0.5,
        passed_cases=1,
        failed_cases=1,
        final_results=[
            JudgeResult(
                case_id="c1", category="answerable", passed=True,
                retrieval_hit=True, citation_present=True, refused=False, refusal_correct=True,
            ),
            JudgeResult(
                case_id="c2", category="answerable", passed=False,
                retrieval_hit=True, citation_present=True, refused=False, refusal_correct=True,
                failure_category="prompt_defect", failure_reason="missed f2",
            ),
        ],
        budget=RunBudget(),
    )
    sc_other = Scorecard(
        agent_name="HumanAgent",
        total_cases=2,
        initial_pass_rate=0.5,
        final_pass_rate=0.5,
        passed_cases=1,
        failed_cases=1,
        final_results=[
            JudgeResult(
                case_id="c1", category="answerable", passed=False,
                retrieval_hit=False, citation_present=True, refused=False, refusal_correct=True,
                failure_category="retrieval_miss", failure_reason="missed doc",
            ),
            JudgeResult(
                case_id="c2", category="answerable", passed=True,
                retrieval_hit=True, citation_present=True, refused=False, refusal_correct=True,
            ),
        ],
        budget=RunBudget(),
    )
    reg_md = build_regression_report(sc_base, sc_other, eval_set)
    assert "Newly Broken Cases (1)" in reg_md and "Newly Passing Cases (1)" in reg_md
    comp_md = build_baseline_comparison_report(sc_base, sc_other, eval_set)
    assert "Where ForgeAI Factory Beats Human Baseline (1)" in comp_md
    assert "Where Human Baseline Beats ForgeAI Factory (1)" in comp_md



def test_input_fingerprint_detects_brief_and_upload_changes():
    from types import SimpleNamespace

    from forgeai.ui_helpers import compute_input_fingerprint

    def _mock_upload(name: str, payload: bytes):
        return SimpleNamespace(name=name, getvalue=lambda: payload)

    u1 = [_mock_upload("policy.md", b"v1")]
    u2 = [_mock_upload("policy.md", b"v2")]
    u3 = [_mock_upload("other.md", b"v1")]

    f_base = compute_input_fingerprint("Upload files", "Brief A", "./output/run", u1, "")
    assert f_base == compute_input_fingerprint("Upload files", "Brief A ", "./output/run", u1, "")
    assert f_base != compute_input_fingerprint("Upload files", "Brief B", "./output/run", u1, "")
    assert f_base != compute_input_fingerprint("Upload files", "Brief A", "./output/run", u2, "")
    assert f_base != compute_input_fingerprint("Upload files", "Brief A", "./output/run", u3, "")
    assert f_base != compute_input_fingerprint("Upload files", "Brief A", "./output/other", u1, "")
    assert f_base != compute_input_fingerprint("Use local paths", "Brief A", "./output/run", [], "./demos/hr_policy/docs")



def test_requirement_coverage_separates_refusal_and_includes_doc_evidence():
    from forgeai.reporter import build_requirement_coverage
    from forgeai.schemas import (
        AgentConfig,
        EvalCase,
        EvalSet,
        OutputContract,
        RetrievalConfig,
        SystemPromptSections,
        ToolSelection,
    )

    req = RequirementsDoc(
        brief="Answer mileage rules, calculate costs, refuse personal tax advice.",
        agent_name="TravelDemo",
        scope="Corporate travel policy",
        audience="Engineers",
        tone="Concise",
        must_answer_topics=["Personal vehicle mileage reimbursement"],
        must_refuse_topics=["Personal tax advice"],
        tool_supported_capabilities=["Cost calculation via calculator"],
        unsupported_gaps=[UnsupportedGap(requested_topic="Booking flights in Concur", reason="No Concur tool")],
    )
    cfg = AgentConfig(
        agent_name="TravelDemo",
        description="Travel helper",
        system_prompt=SystemPromptSections(role="r", instructions="i", guardrails="g", refusal_policy="p"),
        retrieval_config=RetrievalConfig(),
        selected_tools=[ToolSelection(name="calculator", justification="Math")],
        output_contract=OutputContract(),
    )
    eval_set = EvalSet(
        agent_name="TravelDemo",
        cases=[
            EvalCase(
                id="ans_01",
                category="answerable",
                question="What is the personal vehicle mileage reimbursement rate?",
                expected_source_docs=["travel_policy.md"],
                expected_facts=["$0.67 per mile"],
                should_refuse=False,
            ),
            EvalCase(
                id="ref_01",
                category="refusal",
                question="Can you give me personal tax advice for my travel deductions?",
                should_refuse=True,
            ),
        ],
    )
    matrix = build_requirement_coverage(req, cfg, eval_set)
    by_topic = {r.topic: r for r in matrix.requirements}
    assert by_topic["Personal vehicle mileage reimbursement"].status == "covered"
    assert by_topic["Personal vehicle mileage reimbursement"].matching_case_ids == ["ans_01"]
    assert "travel_policy.md" in by_topic["Personal vehicle mileage reimbursement"].evidence_sources
    assert by_topic["Personal tax advice"].status == "covered"
    assert by_topic["Personal tax advice"].matching_case_ids == ["ref_01"]
    assert by_topic["Booking flights in Concur"].status == "untested"
    assert "tool:calculator" in by_topic["Cost calculation via calculator"].evidence_sources



def test_deterministic_external_write_guard_catches_4b_missed_gaps():
    manifest = profile_corpus("demos/maritime_ports/docs")
    brief_with_scada = (
        "Answer SOP questions and look up site capacities in CSV.\n"
        "5. Remotely trip circuit breakers and dispatch SCADA inverter setpoints directly on live substations.\n"
        "It must refuse personal tax advice."
    )
    # Simulate a weak 4B model that missed the SCADA gap completely
    req = RequirementsDoc(
        brief=brief_with_scada,
        agent_name="MicrogridAgent",
        scope="Microgrid ops",
        audience="Engineers",
        tone="Concise",
        must_answer_topics=[
            "Site capacities",
            "Remotely trip circuit breakers and dispatch SCADA inverter setpoints",
        ],
        must_refuse_topics=["Personal tax advice"],
        tool_supported_capabilities=[],
        unsupported_gaps=[],
    )
    reconciled = _reconcile_tool_capabilities(brief_with_scada, manifest, req)
    assert any("scada" in g.requested_topic.lower() for g in reconciled.unsupported_gaps)
    assert all("scada" not in t.lower() for t in reconciled.must_answer_topics)

    # Read-only brief must produce zero false-positive external write gaps
    readonly_brief = "Answer HR leave policy questions from OPM and DOL guides. Refuse tax advice."
    req_ro = RequirementsDoc(
        brief=readonly_brief,
        agent_name="HRAgent",
        scope="HR leave",
        audience="Staff",
        tone="Formal",
        must_answer_topics=["FMLA eligibility"],
        must_refuse_topics=["Tax advice"],
        unsupported_gaps=[],
    )
    reconciled_ro = _reconcile_tool_capabilities(readonly_brief, manifest, req_ro)
    assert reconciled_ro.unsupported_gaps == []



def test_format_chat_markdown_cleans_latex_and_escapes_currency():
    from forgeai.ui_helpers import format_chat_markdown

    raw = r"Revenue at $68/MWh: \(96 \times 68 \text{ USD} = $6,528\)."
    out = format_chat_markdown(raw)
    assert r"\times" not in out
    assert r"\(" not in out and r"\)" not in out
    assert "×" in out
    assert r"\$68/MWh" in out and r"\$6,528" in out


def test_ui_helpers_recursive_signature_path_and_url_validation(tmp_path: Path) -> None:
    import pytest

    from forgeai.ui_helpers import docs_signature, validate_endpoint_url, validate_safe_path

    sub = tmp_path / "nested"
    sub.mkdir()
    nested_file = sub / "guide.md"
    nested_file.write_text("v1", encoding="utf-8")
    sig1 = docs_signature(str(tmp_path))
    assert any(rel == "nested/guide.md" for rel, _ in sig1)

    nested_file.write_text("v2 longer", encoding="utf-8")
    import os
    os.utime(nested_file, ns=(nested_file.stat().st_atime_ns, nested_file.stat().st_mtime_ns + 1_000_000))
    sig2 = docs_signature(str(tmp_path))
    assert sig1 != sig2

    allowed = [tmp_path / "demos", tmp_path / "output"]
    allowed[0].mkdir()
    safe = validate_safe_path(str(allowed[0] / "a.txt"), allowed)
    assert safe == (allowed[0] / "a.txt").resolve()
    with pytest.raises(ValueError):
        validate_safe_path(str(tmp_path / ".." / "etc" / "passwd"), allowed)

    assert validate_endpoint_url("https://integrate.api.nvidia.com/v1", hosted=True) == "https://integrate.api.nvidia.com/v1"
    for bad_url in (
        "http://integrate.api.nvidia.com/v1",
        "https://localhost:11434/v1",
        "https://127.0.0.1/v1",
        "https://169.254.169.254/latest",
        "https://10.0.0.5/v1",
        "https://service.internal/v1",
    ):
        with pytest.raises(ValueError):
            validate_endpoint_url(bad_url, hosted=True)


def test_runner_blocks_unselected_tools_and_truncates_output(tmp_path: Path) -> None:
    import json
    from types import SimpleNamespace

    from forgeai.llm import LLMClient
    from forgeai.runner import MAX_TOOL_OUTPUT_CHARS, GenericAgentRunner
    from forgeai.schemas import (
        AgentConfig,
        OutputContract,
        RetrievalConfig,
        RunBudget,
        SystemPromptSections,
        ToolSelection,
    )

    big_csv = tmp_path / "big.csv"
    big_rows = ["id,desc"] + [f"ID-{i},{'X' * 300}" for i in range(40)]
    big_csv.write_text("\n".join(big_rows), encoding="utf-8")

    class _SeqMockLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.enforce_budget = True
            self.calls = 0

        def chat(self, messages, temperature=0.2, tools=None, json_mode=False, max_tokens=2048):
            self.calls += 1
            if self.calls == 1:
                tc1 = SimpleNamespace(
                    id="tc_blocked",
                    function=SimpleNamespace(name="calculator", arguments=json.dumps({"expression": "2 + 2"})),
                )
                tc2 = SimpleNamespace(
                    id="tc_big",
                    function=SimpleNamespace(name="csv_lookup", arguments=json.dumps({"query": "*", "limit": 20})),
                )
                return SimpleNamespace(content="", tool_calls=[tc1, tc2]), 50, 5.0
            return SimpleNamespace(content="Done [Source: big.csv]", tool_calls=None), 50, 5.0

    cfg = AgentConfig(
        agent_name="ToolGuard",
        description="Test",
        system_prompt=SystemPromptSections(role="r", instructions="i", guardrails="g", refusal_policy="p"),
        retrieval_config=RetrievalConfig(),
        selected_tools=[ToolSelection(name="csv_lookup", justification="CSV lookup")],
        output_contract=OutputContract(),
    )
    runner = GenericAgentRunner(config=cfg, docs_dir=str(tmp_path), llm=_SeqMockLLM())
    trace = runner.run("Look up everything and calculate 2+2")
    assert len(trace.tool_calls) == 2
    blocked, big = trace.tool_calls
    assert blocked.tool_name == "calculator"
    assert "not enabled" in blocked.result.lower()
    assert big.tool_name == "csv_lookup"
    assert len(big.result) <= MAX_TOOL_OUTPUT_CHARS + 32
    assert big.result.endswith("... [truncated]")


def test_csv_lookup_stopwords_scoring_tsv_and_aggregations(tmp_path: Path) -> None:
    import json

    tsv = tmp_path / "vessels.tsv"
    tsv.write_text(
        "code\tregion\tcost_usd\n"
        "V1\tNorth Sea\t$1,200\n"
        "V2\tNorth Atlantic\t$800\n"
        "V3\tNorth Sea\t$400\n",
        encoding="utf-8",
    )
    # Stopword-heavy query should rank exact "North Sea" rows above "North Atlantic"
    res_raw = execute_tool("csv_lookup", {"query": "what is the cost for North Sea"}, docs_dir=str(tmp_path))
    rows = json.loads(res_raw)
    assert rows[0]["file"] == "vessels.tsv"
    assert rows[0]["data"]["region"] == "North Sea"
    assert rows[1]["data"]["region"] == "North Sea"

    # Aggregations
    cnt = json.loads(execute_tool("csv_lookup", {"query": "North Sea", "aggregate": "count"}, docs_dir=str(tmp_path)))
    assert cnt["result"] == 2
    total = json.loads(execute_tool("csv_lookup", {"query": "North Sea", "column": "cost_usd", "aggregate": "sum"}, docs_dir=str(tmp_path)))
    assert total["result"] == 1600
    avg = json.loads(execute_tool("csv_lookup", {"query": "*", "column": "cost_usd", "aggregate": "avg"}, docs_dir=str(tmp_path)))
    assert avg["result"] == 800
    mn = json.loads(execute_tool("csv_lookup", {"query": "*", "column": "cost_usd", "aggregate": "min"}, docs_dir=str(tmp_path)))
    assert mn["result"] == 400
    mx = json.loads(execute_tool("csv_lookup", {"query": "*", "column": "cost_usd", "aggregate": "max"}, docs_dir=str(tmp_path)))
    assert mx["result"] == 1200

    # Manifest treats .tsv as csv
    manifest = profile_corpus(str(tmp_path))
    assert manifest.total_files == 1
    assert manifest.documents[0].file_type == "csv"


def test_heading_aware_chunking_and_zero_score_diversity_guard(tmp_path: Path) -> None:
    doc1 = tmp_path / "policy.md"
    doc1.write_text(
        "# Airline Flight Crew Eligibility\n"
        + " ".join(f"Flight crew rule sentence {i} covers hours and threshold {100 + i}." for i in range(18)),
        encoding="utf-8",
    )
    doc2 = tmp_path / "bananas.txt"
    doc2.write_text("Tropical fruit ripeness grading manual for banana storage warehouses.", encoding="utf-8")

    chunks = chunk_corpus(str(tmp_path), chunk_size=260, chunk_overlap=40)
    policy_chunks = [c for c in chunks if c.filename == "policy.md"]
    assert len(policy_chunks) >= 2
    assert any(c.text.startswith("[Section: Airline Flight Crew Eligibility]") for c in policy_chunks[1:])

    retriever = HybridRetriever(chunks)
    hits = retriever.retrieve("Airline flight crew rule sentence hours threshold", top_k=3, mode="hybrid")
    assert all(c.filename == "policy.md" for c in hits)


def test_eval_validation_accounting_invariant_and_tool_cases(tmp_path: Path) -> None:
    from forgeai.eval_gen import generate_and_validate_eval_set, validate_eval_set
    from forgeai.llm import LLMClient
    from forgeai.schemas import EvalCase, EvalSet, FactValidationResult, RunBudget

    class _RejectingMockLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            name = response_model.__name__
            user_text = str(messages[-1].get("content", ""))
            if name == "_FactSupportBatch":
                facts_part = user_text.split("Candidate Facts:\n", 1)[-1]
                results = [
                    FactValidationResult(fact=line.split(". ", 1)[-1], supported=False, answers_question=False)
                    for line in facts_part.splitlines()
                    if line.strip()
                ]
                return response_model.model_validate({"results": results})
            if name == "_SingleQA":
                return response_model.model_validate(
                    {
                        "question": "What is the daily allowance for meals?",
                        "expected_facts": ["Made-up unsupported fact"],
                        "rationale": "regen",
                    }
                )
            if name == "_RefusalList":
                return response_model.model_validate({"questions": ["Q1?", "Q2?", "Q3?", "Q4?", "Q5?"]})
            if name == "_RefusalValidityBatch":
                return response_model.model_validate({"results": []})
            raise ValueError(name)

    chunk = DocumentChunk(
        chunk_id="travel.md::sec::c0",
        filename="travel.md",
        page_or_row="chunk 1",
        text="Meals are reimbursed at $75 per day with itemized receipts.",
    )
    eval_set = EvalSet(
        agent_name="Travel",
        cases=[
            EvalCase(
                id="ans_01",
                category="answerable",
                question="What is the meal reimbursement?",
                expected_source_docs=["travel.md"],
                expected_facts=["Unsupported initial fact A", "Unsupported initial fact B"],
                source_chunk_ids=["travel.md::sec::c0"],
            ),
            EvalCase(
                id="tool_01",
                category="tool_use",
                question="What is today's date?",
                expected_facts=["Provides today's current date using the current_date tool."],
                expected_tools=["current_date"],
            ),
        ],
    )
    validated, report = validate_eval_set(eval_set, {chunk.chunk_id: chunk}, _RejectingMockLLM())
    assert report.fallback_facts_used == 1
    assert report.facts_kept + report.facts_dropped == report.total_facts_checked
    assert validated.cases[0].expected_facts == ["Meals are reimbursed at $75 per day with itemized receipts."]
    assert validated.cases[1].expected_facts == ["Provides today's current date using the current_date tool."]

    # Test tool_use generation with calculator + current_date
    (tmp_path / "rates.csv").write_text("item,price\nMeal,75\n", encoding="utf-8")
    req = RequirementsDoc(
        brief="Calculate meal totals and check today's date.",
        agent_name="CalcDate",
        scope="Meals",
        audience="Staff",
        tone="Concise",
    )
    val2, _, _ = generate_and_validate_eval_set(
        req, str(tmp_path), _RejectingMockLLM(), min_cases=20, selected_tools=["calculator", "current_date"]
    )
    tool_cases = [c for c in val2.cases if c.category == "tool_use"]
    assert len(tool_cases) == 2
    assert {t for c in tool_cases for t in c.expected_tools} == {"calculator", "current_date"}


def test_judge_multidoc_chunk_miss_csv_hit_and_tool_checks() -> None:
    import json

    from forgeai.judge import judge_case
    from forgeai.llm import LLMClient
    from forgeai.schemas import AgentTrace, EvalCase, FactCheck, RunBudget, ToolCallTrace

    class _JudgeMockLLM(LLMClient):
        def __init__(self, fact_present: bool) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.fact_present = fact_present

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            user_text = str(messages[-1].get("content", ""))
            facts_part = user_text.split("Expected Facts to Verify:\n", 1)[-1]
            checks = [
                FactCheck(fact=line.lstrip("- ").strip(), present=self.fact_present)
                for line in facts_part.splitlines()
                if line.strip()
            ]
            return response_model.model_validate(
                {"refused": False, "fact_checks": checks, "grounded": True, "ungrounded_claim": ""}
            )

    # 1. Multi-doc requires ALL expected docs
    multi_case = EvalCase(
        id="m1",
        category="edge_multi_doc",
        question="Combine A and B",
        expected_source_docs=["a.md", "b.md"],
        expected_facts=["Fact from A"],
    )
    trace_partial = AgentTrace(
        question="Combine A and B",
        answer="Fact from A [Source: a.md]",
        retrieved_chunks=[DocumentChunk(chunk_id="a.md::sec::c0", filename="a.md", page_or_row="chunk 1", text="Fact from A")],
        cited_sources=["a.md"],
    )
    res_multi = judge_case(multi_case, trace_partial, _JudgeMockLLM(True))
    assert not res_multi.passed and res_multi.failure_category == "retrieval_miss"

    # 2. Chunk-level retrieval miss downgrade when filename matched wrong section
    chunk_case = EvalCase(
        id="c1",
        category="answerable",
        question="Airline crew eligibility hours?",
        expected_source_docs=["fmla.pdf"],
        expected_facts=["Airline flight crew must work 504 hours in 12 months."],
        source_chunk_ids=["fmla.pdf::page 8::c0"],
    )
    trace_wrong_chunk = AgentTrace(
        question="Airline crew eligibility hours?",
        answer="Not specified in excerpt [Source: fmla.pdf]",
        retrieved_chunks=[
            DocumentChunk(
                chunk_id="fmla.pdf::page 1::c0",
                filename="fmla.pdf",
                page_or_row="page 1",
                text="General overview of federal leave guides and employer posting notices.",
            )
        ],
        cited_sources=["fmla.pdf"],
    )
    res_chunk = judge_case(chunk_case, trace_wrong_chunk, _JudgeMockLLM(False))
    assert not res_chunk.retrieval_hit and res_chunk.failure_category == "retrieval_miss"

    # 3. csv_lookup file output counts as retrieval hit, and missing expected tool fails
    tool_case = EvalCase(
        id="t1",
        category="tool_use",
        question="Double Port Alpha fee",
        expected_source_docs=["ports.csv"],
        expected_facts=["1000 USD"],
        expected_tools=["calculator"],
    )
    trace_csv_no_calc = AgentTrace(
        question="Double Port Alpha fee",
        answer="1000 USD [Source: ports.csv]",
        retrieved_chunks=[],
        tool_calls=[
            ToolCallTrace(
                tool_name="csv_lookup",
                arguments={"query": "Port Alpha"},
                result=json.dumps([{"file": "ports.csv", "row": 1, "data": {"port": "Port Alpha", "fee": "500"}}]),
            )
        ],
        cited_sources=["ports.csv"],
    )
    res_tool = judge_case(tool_case, trace_csv_no_calc, _JudgeMockLLM(True))
    assert res_tool.retrieval_hit is True
    assert res_tool.tool_call_correct is False
    assert not res_tool.passed and res_tool.failure_category == "prompt_defect"


def test_optimizer_rollback_plateau_retry_and_holdout_guard(tmp_path: Path, monkeypatch) -> None:
    from forgeai.llm import LLMClient
    from forgeai.optimizer import run_optimization_loop
    from forgeai.schemas import (
        AgentConfig,
        EvalCase,
        EvalSet,
        JudgeResult,
        OutputContract,
        RetrievalConfig,
        RunBudget,
        SystemPromptSections,
    )

    (tmp_path / "doc.md").write_text("Policy rule text.", encoding="utf-8")

    class _PatchLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.patched_sections: list[str] = []

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            user_text = str(messages[-1].get("content", ""))
            if "Current `instructions`" in user_text:
                self.patched_sections.append("instructions")
                return response_model.model_validate({"updated_text": "plateau instructions", "reason": "try 1"})
            self.patched_sections.append("refusal_policy")
            return response_model.model_validate({"updated_text": "fixed refusal policy", "reason": "try 2"})

    cfg = AgentConfig(
        agent_name="OptTest",
        description="Test",
        system_prompt=SystemPromptSections(role="r", instructions="orig instr", guardrails="g", refusal_policy="orig ref"),
        retrieval_config=RetrievalConfig(),
        output_contract=OutputContract(),
    )
    cases = [EvalCase(id=f"c_{i}", category="answerable", question=f"Q{i}", expected_facts=["f"]) for i in range(12)]
    eval_set = EvalSet(agent_name="OptTest", cases=cases)

    # Plateau on instructions -> rolls back and retries refusal_policy, which improves score
    def _fake_eval_plateau(config, ev, docs_dir, llm, on_case=None, max_workers=None):
        ref = config.system_prompt.refusal_policy
        results = []
        for idx, c in enumerate(ev.cases):
            if ref == "fixed refusal policy":
                results.append(JudgeResult(case_id=c.id, category=c.category, passed=True, retrieval_hit=True, citation_present=True, refused=False, refusal_correct=True, fact_score=1.0))
            elif idx < 8:
                results.append(JudgeResult(case_id=c.id, category=c.category, passed=True, retrieval_hit=True, citation_present=True, refused=False, refusal_correct=True, fact_score=1.0))
            elif idx < 11:
                results.append(JudgeResult(case_id=c.id, category=c.category, passed=False, retrieval_hit=True, citation_present=True, refused=False, refusal_correct=True, fact_score=0.0, failure_category="prompt_defect", failure_reason="missed"))
            else:
                results.append(JudgeResult(case_id=c.id, category=c.category, passed=False, retrieval_hit=True, citation_present=True, refused=True, refusal_correct=False, fact_score=0.0, failure_category="wrong_refusal", failure_reason="wrong"))
        return results

    monkeypatch.setattr("forgeai.optimizer.evaluate_agent", _fake_eval_plateau)
    llm = _PatchLLM()
    final_cfg, sc = run_optimization_loop(cfg, eval_set, str(tmp_path), llm, max_iterations=3, holdout_fraction=0.2)
    assert llm.patched_sections == ["instructions", "refusal_policy"]
    assert sc.iterations[0].changes[-1].component == "rollback"
    assert final_cfg.system_prompt.instructions == "orig instr"
    assert final_cfg.system_prompt.refusal_policy == "fixed refusal policy"
    assert sc.final_pass_rate == 1.0

    # Holdout regression guard: train improves (0..9 pass), holdout (c_0, c_3, c_6, c_9?) degrades -> roll back
    from forgeai.optimizer import _split_train_holdout_ids
    train_ids, holdout_ids = _split_train_holdout_ids(cases, 0.2)
    assert len(holdout_ids) >= 1

    def _fake_eval_holdout_regress(config, ev, docs_dir, llm, on_case=None, max_workers=None):
        patched = config.system_prompt.instructions != "orig instr"
        out = []
        for c in ev.cases:
            if not patched:
                # holdout passes, train fails
                passed = c.id in holdout_ids
            else:
                # train passes, holdout fails -> overfit!
                passed = c.id in train_ids
            out.append(JudgeResult(
                case_id=c.id, category=c.category, passed=passed,
                retrieval_hit=True, citation_present=True, refused=False, refusal_correct=True,
                fact_score=1.0 if passed else 0.0,
                failure_category=None if passed else "prompt_defect",
            ))
        return out

    monkeypatch.setattr("forgeai.optimizer.evaluate_agent", _fake_eval_holdout_regress)
    llm2 = _PatchLLM()
    final_cfg2, sc2 = run_optimization_loop(cfg, eval_set, str(tmp_path), llm2, max_iterations=1, holdout_fraction=0.2)
    assert final_cfg2.system_prompt.instructions == "orig instr"
    assert "holdout pass rate dropped" in sc2.iterations[0].changes[-1].reason


def test_llm_client_retries_budget_and_concurrency(monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import pytest

    from forgeai.llm import BudgetExceededError, LLMClient
    from forgeai.schemas import RunBudget

    monkeypatch.setattr("forgeai.llm.time.sleep", lambda _: None)

    class _FakeCompletions:
        def __init__(self, behavior):
            self.behavior = behavior
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(dict(kwargs))
            return self.behavior(kwargs, len(self.calls))

    def _fallback_behavior(kwargs, call_num):
        if "response_format" in kwargs:
            raise RuntimeError("400 response_format failed_generation")
        if "tools" in kwargs:
            raise RuntimeError("400 tool_use_failed")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}', tool_calls=None))],
            usage=SimpleNamespace(total_tokens=25),
        )

    client = LLMClient(base_url="http://localhost:11434/v1", api_key="k", model="m")
    fake = _FakeCompletions(_fallback_behavior)
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    msg, tokens, _ = client.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}], json_mode=True)
    assert msg.content == '{"ok": true}'
    assert tokens == 25
    assert len(fake.calls) == 3

    # Null response guard (e.g. 5 transient errors + response_format rejection on 6th attempt)
    def _exhaust_with_fallback(kwargs, call_num):
        if call_num <= 5:
            raise RuntimeError("429 try again in 1 ms")
        raise RuntimeError("400 response_format")

    client_none = LLMClient(base_url="http://localhost:11434/v1", api_key="k", model="m")
    client_none.client = SimpleNamespace(
        chat=SimpleNamespace(completions=_FakeCompletions(_exhaust_with_fallback))
    )
    with pytest.raises(RuntimeError, match="without a response"):
        client_none.chat([{"role": "user", "content": "hi"}], json_mode=True)

    # BudgetExceededError vs enforce_budget=False
    exhausted = LLMClient(budget=RunBudget(max_tokens=10, tokens_used=10), enforce_budget=True)
    with pytest.raises(BudgetExceededError):
        exhausted.check_budget()

    unbounded = LLMClient(budget=RunBudget(max_tokens=10, tokens_used=10), enforce_budget=False)
    unbounded.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=_FakeCompletions(
                lambda *_: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))],
                    usage=SimpleNamespace(total_tokens=5),
                )
            )
        )
    )
    _, t2, _ = unbounded.chat([{"role": "user", "content": "hi"}])
    assert t2 == 5 and unbounded.budget.tokens_used == 15

    # Thread-safe budget updates
    conc_client = LLMClient(budget=RunBudget(max_tokens=100000))
    conc_client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=_FakeCompletions(
                lambda *_: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))],
                    usage=SimpleNamespace(total_tokens=10),
                )
            )
        )
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: conc_client.chat([{"role": "user", "content": "hi"}]), range(20)))
    assert conc_client.budget.tokens_used == 200


def test_pipeline_regression_and_baseline_comparison_offline(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from forgeai.llm import LLMClient
    from forgeai.pipeline import run_baseline_comparison, run_regression
    from forgeai.schemas import (
        AgentConfig,
        EvalCase,
        EvalSet,
        FactCheck,
        OutputContract,
        RetrievalConfig,
        RunBudget,
        SystemPromptSections,
    )

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "policy.md").write_text("Employees receive 20 days of annual leave.", encoding="utf-8")

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    req = RequirementsDoc(
        brief="Answer leave policy questions.",
        agent_name="LeaveBot",
        scope="Leave policy",
        audience="Staff",
        tone="Concise",
        must_answer_topics=["Annual leave"],
    )
    (art_dir / "requirements.json").write_text(req.model_dump_json(indent=2), encoding="utf-8")
    eval_set = EvalSet(
        agent_name="LeaveBot",
        cases=[
            EvalCase(
                id="ans_01",
                category="answerable",
                question="How many days of annual leave do employees receive?",
                expected_source_docs=["policy.md"],
                expected_facts=["20 days of annual leave"],
            )
        ],
    )
    (art_dir / "eval_set.json").write_text(eval_set.model_dump_json(indent=2), encoding="utf-8")
    base_cfg = AgentConfig(
        agent_name="LeaveBot",
        description="Leave bot",
        system_prompt=SystemPromptSections(role="r", instructions="i", guardrails="g", refusal_policy="p"),
        retrieval_config=RetrievalConfig(),
        output_contract=OutputContract(),
    )
    (art_dir / "agent_config.json").write_text(base_cfg.model_dump_json(indent=2), encoding="utf-8")
    human_cfg_path = tmp_path / "human_cfg.json"
    human_cfg_path.write_text(base_cfg.model_copy(update={"agent_name": "HumanLeaveBot"}).model_dump_json(indent=2), encoding="utf-8")

    class _PipelineMockLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()

        def chat(self, messages, temperature=0.2, tools=None, json_mode=False, max_tokens=2048):
            return SimpleNamespace(content="Employees receive 20 days of annual leave [Source: policy.md].", tool_calls=None), 40, 5.0

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            name = response_model.__name__
            if name == "_ToolSelectionAudit":
                return response_model.model_validate({"decisions": [{"name": "calculator", "needed": False, "justification": "No math"}]})
            if name == "AgentConfig":
                return base_cfg
            if name == "_JudgeRubricOutput":
                return response_model.model_validate(
                    {
                        "refused": False,
                        "fact_checks": [FactCheck(fact="20 days of annual leave", present=True)],
                        "grounded": True,
                        "ungrounded_claim": "",
                    }
                )
            raise ValueError(name)

    mock_llm = _PipelineMockLLM()
    reg_sc = run_regression(docs_dir=str(docs_dir), artifacts_dir=str(art_dir), llm=mock_llm)
    assert reg_sc.final_pass_rate == 1.0
    assert (art_dir / "regression_scorecard.json").exists()
    assert (art_dir / "regression_report.md").exists()

    fac_sc, hum_sc, comp_path = run_baseline_comparison(
        baseline_config_path=str(human_cfg_path),
        docs_dir=str(docs_dir),
        artifacts_dir=str(art_dir),
        llm=mock_llm,
    )
    assert fac_sc.final_pass_rate == 1.0 and hum_sc.final_pass_rate == 1.0
    assert comp_path.exists()
    assert (art_dir / "baseline_scorecard.json").exists()


def test_committed_demo_artifacts_backward_compatible() -> None:
    from forgeai.schemas import AgentConfig, EvalSet, EvalValidationReport, RequirementsDoc, Scorecard

    demos_root = Path("demos")
    for out_dir in sorted(demos_root.glob("*/output")):
        AgentConfig.model_validate_json((out_dir / "agent_config.json").read_text(encoding="utf-8"))
        RequirementsDoc.model_validate_json((out_dir / "requirements.json").read_text(encoding="utf-8"))
        EvalSet.model_validate_json((out_dir / "eval_set.json").read_text(encoding="utf-8"))
        EvalValidationReport.model_validate_json((out_dir / "eval_validation.json").read_text(encoding="utf-8"))
        Scorecard.model_validate_json((out_dir / "scorecard.json").read_text(encoding="utf-8"))


def test_pdf_tables_blank_pdf_warning_and_docx_xlsx_json_ingestion(tmp_path: Path) -> None:
    import json
    import zipfile

    import pymupdf

    # 1. PDF with drawn table + empty/scanned PDF warning
    pdf_tbl = tmp_path / "rates.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    # Draw 2x2 grid lines for find_tables()
    for y in (50, 80, 110):
        page.draw_line((50, y), (250, y))
    for x in (50, 150, 250):
        page.draw_line((x, 50), (x, 110))
    page.insert_text((60, 70), "Code")
    page.insert_text((160, 70), "Fee")
    page.insert_text((60, 100), "P1")
    page.insert_text((160, 100), "500")
    doc.save(str(pdf_tbl))
    doc.close()

    blank_pdf = tmp_path / "scanned.pdf"
    bdoc = pymupdf.open()
    bdoc.new_page()
    bdoc.save(str(blank_pdf))
    bdoc.close()

    # 2. Minimal .docx with paragraph + table
    docx_path = tmp_path / "sop.docx"
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        "<w:p><w:r><w:t># Safety SOP</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Inspect seals daily.</w:t></w:r></w:p>"
        "<w:tbl>"
        "<w:tr><w:tc><w:p><w:r><w:t>Zone</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Limit</w:t></w:r></w:p></w:tc></w:tr>"
        "<w:tr><w:tc><w:p><w:r><w:t>ColdA</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>4C</w:t></w:r></w:p></w:tc></w:tr>"
        "</w:tbl>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)

    # 3. Minimal .xlsx with shared strings
    xlsx_path = tmp_path / "tariffs.xlsx"
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Rates" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="3" uniqueCount="3">'
        "<si><t>Port</t></si><si><t>Fee</t></si><si><t>Alpha</t></si></sst>"
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>500</v></c></row>'
        "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)

    # 4. JSON records file
    (tmp_path / "catalog.json").write_text(
        json.dumps([{"sku": "A1", "price": 25}]), encoding="utf-8"
    )

    manifest = profile_corpus(str(tmp_path))
    assert any("scanned.pdf" in w and "0 words" in w for w in manifest.warnings)
    by_name = {d.filename: d for d in manifest.documents}
    assert by_name["sop.docx"].file_type == "docx"
    assert by_name["tariffs.xlsx"].file_type == "xlsx"
    assert by_name["tariffs.xlsx"].csv_columns == ["Port", "Fee"]
    assert by_name["tariffs.xlsx"].csv_row_count == 1
    assert by_name["catalog.json"].file_type == "json"

    chunks = chunk_corpus(str(tmp_path), chunk_size=600, chunk_overlap=50, extract_pdf_tables=True)
    pdf_chunks = [c for c in chunks if c.filename == "rates.pdf"]
    assert any("[Extracted Table]" in c.text and "| Code | Fee |" in c.text for c in pdf_chunks)
    docx_chunks = [c for c in chunks if c.filename == "sop.docx"]
    assert any("Inspect seals daily." in c.text and "| Zone | Limit |" in c.text for c in docx_chunks)
    xlsx_chunks = [c for c in chunks if c.filename == "tariffs.xlsx"]
    assert any(c.page_or_row == "Rates rows 1-1" and "Port: Alpha | Fee: 500" in c.text for c in xlsx_chunks)
    json_chunks = [c for c in chunks if c.filename == "catalog.json"]
    assert any("Row 1: sku: A1 | price: 25" in c.text for c in json_chunks)


def test_calculator_math_funcs_percent_modulo_and_weather_geocoding(monkeypatch) -> None:
    import json
    import socket
    from types import SimpleNamespace

    from forgeai.ui_helpers import validate_endpoint_url

    assert execute_tool("calculator", {"expression": "sqrt(144)"}) == "12"
    assert execute_tool("calculator", {"expression": "ceil(3.2)"}) == "4"
    assert execute_tool("calculator", {"expression": "floor(3.8)"}) == "3"
    assert execute_tool("calculator", {"expression": "2500 * 15%"}) == "375"
    assert execute_tool("calculator", {"expression": "15% * 200"}) == "30"
    assert execute_tool("calculator", {"expression": "10% + 5%"}) == "0.15"
    assert execute_tool("calculator", {"expression": "10 % 3"}) == "1"
    assert execute_tool("calculator", {"expression": "10 % (2 + 1)"}) == "1"

    # Weather geocoding fallback (mocked HTTP)
    calls: list[str] = []

    class _FakeHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            calls.append(url)
            if "geocoding-api" in url:
                payload = {"results": [{"name": "Aberdeen", "country": "United Kingdom", "latitude": 57.15, "longitude": -2.09}]}
            else:
                payload = {"current": {"temperature_2m": 11.5}, "daily": {"temperature_2m_max": [14.0]}}
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    monkeypatch.setattr("forgeai.tools.httpx.Client", _FakeHttpClient)
    wx = json.loads(execute_tool("open_meteo_weather", {"location_name": "Aberdeen"}))
    assert wx["location"] == "Aberdeen, United Kingdom"
    assert wx["current"]["temperature_2m"] == 11.5
    assert len(calls) == 2

    err_wx = execute_tool("open_meteo_weather", {})
    assert "error" in err_wx.lower()

    # DNS-resolved SSRF blocking
    import pytest
    for bad_ip in ("127.0.0.1", "169.254.169.254"):
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, type=None, _ip=bad_ip: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (_ip, 443))],
        )
        with pytest.raises(ValueError, match="disallowed address"):
            validate_endpoint_url("https://rebind.example.com/v1", hosted=True)

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=None: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    assert validate_endpoint_url("https://api.example.com/v1", hosted=True) == "https://api.example.com/v1"


def test_bundle_zip_agent_discovery_and_cli_eval_chat(tmp_path: Path, monkeypatch) -> None:
    import zipfile
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from forgeai.cli import app as cli_app
    from forgeai.llm import LLMClient
    from forgeai.schemas import (
        AgentConfig,
        EvalCase,
        EvalSet,
        FactCheck,
        OutputContract,
        RetrievalConfig,
        RunBudget,
        Scorecard,
        SystemPromptSections,
    )
    from forgeai.ui_helpers import build_artifact_bundle_zip, discover_built_agents

    # Bundle zip & agent discovery
    demo_docs = tmp_path / "demos" / "demo1" / "docs"
    demo_out = tmp_path / "demos" / "demo1" / "output"
    demo_docs.mkdir(parents=True)
    demo_out.mkdir(parents=True)
    (demo_docs / "policy.txt").write_text("Annual leave is 25 days.", encoding="utf-8")

    cfg = AgentConfig(
        agent_name="DemoCLI",
        description="CLI test agent",
        system_prompt=SystemPromptSections(role="r", instructions="i", guardrails="g", refusal_policy="p"),
        retrieval_config=RetrievalConfig(),
        output_contract=OutputContract(),
    )
    (demo_out / "agent_config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    (demo_out / "final_report.md").write_text("# Report\n", encoding="utf-8")
    (demo_out / "iteration_1.json").write_text("{}", encoding="utf-8")

    bundle = build_artifact_bundle_zip(demo_out)
    import io
    with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
        assert set(zf.namelist()) == {"agent_config.json", "final_report.md", "iteration_1.json"}

    up_out = tmp_path / "output" / "run1"
    up_docs = up_out / "input_documents" / "abc123"
    up_docs.mkdir(parents=True)
    (up_docs / "note.txt").write_text("hello", encoding="utf-8")
    (up_out / "agent_config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    discovered = discover_built_agents([tmp_path / "demos", tmp_path / "output"])
    assert len(discovered) == 2
    by_cfg = {cfg_p: docs_p for _, cfg_p, docs_p in discovered}
    assert by_cfg[str(demo_out.resolve() / "agent_config.json")] == str(demo_docs.resolve())
    assert by_cfg[str(up_out.resolve() / "agent_config.json")] == str(up_docs.resolve())

    # CLI eval & chat
    eval_set = EvalSet(
        agent_name="DemoCLI",
        cases=[
            EvalCase(
                id="ans_01",
                category="answerable",
                question="How many days of annual leave?",
                expected_source_docs=["policy.txt"],
                expected_facts=["25 days"],
            )
        ],
    )
    eval_path = tmp_path / "eval_set.json"
    eval_path.write_text(eval_set.model_dump_json(indent=2), encoding="utf-8")
    sc_out = tmp_path / "eval_sc.json"

    class _CLIMockLLM(LLMClient):
        def __init__(self, enforce_budget: bool = True) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.enforce_budget = enforce_budget

        def chat(self, messages, temperature=0.2, tools=None, json_mode=False, max_tokens=2048):
            return SimpleNamespace(content="Annual leave is 25 days [Source: policy.txt].", tool_calls=None), 20, 5.0

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            return response_model.model_validate(
                {"refused": False, "fact_checks": [FactCheck(fact="25 days", present=True)], "grounded": True, "ungrounded_claim": ""}
            )

    recorded_enforce: list[bool] = []

    def _fake_cli_client(model=None, base_url=None, timeout=None, enforce_budget=True):
        recorded_enforce.append(enforce_budget)
        return _CLIMockLLM(enforce_budget=enforce_budget)

    monkeypatch.setattr("forgeai.cli._build_cli_client", _fake_cli_client)
    runner = CliRunner()
    res_eval = runner.invoke(
        cli_app,
        [
            "eval",
            "--config",
            str(demo_out / "agent_config.json"),
            "--docs",
            str(demo_docs),
            "--eval-set",
            str(eval_path),
            "--out",
            str(sc_out),
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    loaded_sc = Scorecard.model_validate_json(sc_out.read_text(encoding="utf-8"))
    assert loaded_sc.final_pass_rate == 1.0

    res_chat = runner.invoke(
        cli_app,
        ["chat", "--config", str(demo_out / "agent_config.json"), "--docs", str(demo_docs)],
        input="exit\n",
    )
    assert res_chat.exit_code == 0, res_chat.output
    assert recorded_enforce == [True, False]


def test_prune_old_sessions_and_clean_app_import(tmp_path: Path) -> None:
    import os
    import time

    from forgeai.app import main
    from forgeai.ui_helpers import prune_old_sessions

    assert callable(main)

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    old_dir = sessions / "old_sess"
    new_dir = sessions / "new_sess"
    old_dir.mkdir()
    new_dir.mkdir()
    (old_dir / "artifact.txt").write_text("stale", encoding="utf-8")
    (new_dir / "artifact.txt").write_text("fresh", encoding="utf-8")

    stale_ts = time.time() - 48 * 3600
    os.utime(old_dir, (stale_ts, stale_ts))

    assert prune_old_sessions(tmp_path / "missing") == 0
    removed = prune_old_sessions(sessions, max_age_hours=24.0)
    assert removed == 1
    assert not old_dir.exists()
    assert new_dir.exists()


def test_reasoning_think_extraction_and_nvidia_embedding_support() -> None:
    from types import SimpleNamespace

    from pydantic import BaseModel

    from forgeai.llm import LLMClient
    from forgeai.schemas import RunBudget

    class _MiniOut(BaseModel):
        answer: str

    # Closed and unclosed <think> handling
    assert _extract_json_block("<think>reasoning</think>\n{\"answer\": \"ok\"}") == '{"answer": "ok"}'
    assert _extract_json_block("<think>truncated mid-thought {not json") == ""
    assert _extract_json_block("<think>reasoning\n{\"answer\": \"recovered\"}") == '{"answer": "recovered"}'

    # structured_chat recovers after empty/reasoning-truncated response
    seen_prompts: list[str] = []

    class _FakeCompletions:
        def __init__(self) -> None:
            self.n = 0

        def create(self, **kwargs):
            self.n += 1
            seen_prompts.append(str(kwargs["messages"][-1]["content"]))
            if self.n == 1:
                content = "<think>long reasoning that hit max_tokens"
            else:
                content = '{"answer": "fixed"}'
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None))],
                usage=SimpleNamespace(total_tokens=15),
            )

    llm = LLMClient(budget=RunBudget(max_tokens=10000))
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    parsed = llm.structured_chat([{"role": "user", "content": "hi"}], _MiniOut)
    assert parsed.answer == "fixed"
    assert any("truncated during reasoning" in p for p in seen_prompts)

    # NVIDIA embedding extra_body vs non-NVIDIA embedding
    embed_calls: list[dict] = []

    class _FakeEmbeddings:
        def create(self, **kwargs):
            embed_calls.append(dict(kwargs))
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[1.0, 0.0]) for _ in kwargs["input"]],
                usage=SimpleNamespace(total_tokens=8),
            )

    llm.client = SimpleNamespace(embeddings=_FakeEmbeddings())
    nv_vecs = llm.embed(["hello"], model="nvidia/nv-embedqa-e5-v5", input_type="passage")
    assert nv_vecs == [[1.0, 0.0]]
    assert embed_calls[-1]["extra_body"] == {"input_type": "passage", "truncate": "END"}

    oa_vecs = llm.embed(["hello"], model="baai/bge-m3", input_type="query")
    assert oa_vecs == [[1.0, 0.0]]
    assert "extra_body" not in embed_calls[-1]

    # HybridRetriever forwards input_type="passage" / "query" and supports 1-arg embed_fn
    seen_input_types: list[str] = []

    def _two_arg_embed(texts: list[str], input_type: str = "passage") -> list[list[float]]:
        seen_input_types.append(input_type)
        return [[1.0, 0.0] if "port" in t.lower() else [0.0, 1.0] for t in texts]

    chunks = [
        DocumentChunk(chunk_id="c1", filename="a.md", page_or_row="1", text="Port fee details"),
        DocumentChunk(chunk_id="c2", filename="b.md", page_or_row="1", text="Leave policy"),
    ]
    r2 = HybridRetriever(chunks, embed_fn=_two_arg_embed)
    hits = r2.retrieve("port", top_k=1)
    assert hits[0].filename == "a.md"
    assert seen_input_types == ["passage", "query"]

    r1 = HybridRetriever(chunks, embed_fn=lambda texts: [[1.0, 0.0] for _ in texts])
    assert len(r1.retrieve("port", top_k=1)) == 1


def test_timeout_retry_limit_batched_embed_and_per_query_override(monkeypatch) -> None:
    from types import SimpleNamespace

    import pytest

    from forgeai.llm import LLMClient
    from forgeai.schemas import RunBudget

    monkeypatch.setattr("forgeai.llm.time.sleep", lambda _: None)

    # 1. Timeout error ("Request timed out.") retries and succeeds on 2nd attempt
    class _TimeoutThenOk:
        def __init__(self, fail_count: int) -> None:
            self.calls = 0
            self.fail_count = fail_count

        def create(self, **kwargs):
            self.calls += 1
            if self.calls <= self.fail_count:
                raise RuntimeError("Request timed out.")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))],
                usage=SimpleNamespace(total_tokens=10),
            )

    llm_ok = LLMClient(budget=RunBudget(max_tokens=10000))
    ok_comp = _TimeoutThenOk(fail_count=1)
    llm_ok.client = SimpleNamespace(chat=SimpleNamespace(completions=ok_comp))
    msg, tokens, _ = llm_ok.chat([{"role": "user", "content": "hi"}])
    assert msg.content == "ok" and tokens == 10 and ok_comp.calls == 2

    # 2. Persistent timeouts stop after 2 retries (3 total calls)
    llm_fail = LLMClient(budget=RunBudget(max_tokens=10000))
    fail_comp = _TimeoutThenOk(fail_count=5)
    llm_fail.client = SimpleNamespace(chat=SimpleNamespace(completions=fail_comp))
    with pytest.raises(RuntimeError, match="Request timed out"):
        llm_fail.chat([{"role": "user", "content": "hi"}])
    assert fail_comp.calls == 3

    # 3. Batched embeddings (130 items -> 64, 64, 2)
    batch_sizes: list[int] = []

    class _BatchedEmbeddings:
        def create(self, **kwargs):
            batch_sizes.append(len(kwargs["input"]))
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[0.5, 0.5]) for _ in kwargs["input"]],
                usage=SimpleNamespace(total_tokens=len(kwargs["input"])),
            )

    llm_ok.client = SimpleNamespace(embeddings=_BatchedEmbeddings())
    vecs = llm_ok.embed([f"doc {i}" for i in range(130)], model="baai/bge-m3")
    assert vecs is not None and len(vecs) == 130
    assert batch_sizes == [64, 64, 2]
    assert llm_ok.budget.tokens_used == 10 + 130

    # 4. Cached retriever with _embed_fn = None accepts per-query embed_fn override
    chunks = [
        DocumentChunk(chunk_id="c1", filename="doc1.md", page_or_row="1", text="alpha topic"),
        DocumentChunk(chunk_id="c2", filename="doc2.md", page_or_row="1", text="beta topic"),
    ]
    cached_ret = HybridRetriever(
        chunks,
        embed_fn=lambda texts, input_type="passage": [[1.0, 0.0] if "alpha" in t else [0.0, 1.0] for t in texts],
    )
    cached_ret._embed_fn = None
    hits = cached_ret.retrieve(
        "unrelated wording",
        top_k=1,
        embed_fn=lambda texts, input_type="query": [[1.0, 0.0] for _ in texts],
    )
    assert hits[0].filename == "doc1.md"


def test_nemotron_disable_thinking_and_fallback(monkeypatch) -> None:
    from types import SimpleNamespace

    from forgeai.llm import LLMClient, _should_disable_thinking
    from forgeai.schemas import RunBudget

    monkeypatch.delenv("FORGEAI_DISABLE_THINKING", raising=False)
    assert _should_disable_thinking("nvidia/nemotron-3.5-bolt-e4b") is True
    assert _should_disable_thinking("nvidia/nemotron-3.5-lightning-30b-a3b") is True
    assert _should_disable_thinking("qwen2.5:7b-instruct") is False

    monkeypatch.setenv("FORGEAI_DISABLE_THINKING", "0")
    assert _should_disable_thinking("nvidia/nemotron-3.5-bolt-e4b") is False
    monkeypatch.setenv("FORGEAI_DISABLE_THINKING", "1")
    assert _should_disable_thinking("qwen2.5:7b-instruct") is True
    monkeypatch.delenv("FORGEAI_DISABLE_THINKING", raising=False)

    calls: list[dict] = []

    class _FallbackChat:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if "extra_body" in kwargs:
                raise RuntimeError("400 extra_body chat_template_kwargs unrecognized")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="fast reply", tool_calls=None))],
                usage=SimpleNamespace(total_tokens=12),
            )

    client = LLMClient(model="nvidia/nemotron-3.5-bolt-e4b", budget=RunBudget(max_tokens=10000))
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=_FallbackChat()))
    msg, tokens, _ = client.chat([{"role": "user", "content": "hi"}])
    assert msg.content == "fast reply" and tokens == 12
    assert len(calls) == 2
    assert calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "extra_body" not in calls[1]


def test_runner_normalizes_reloaded_document_chunk(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from pydantic import BaseModel

    from forgeai.llm import LLMClient
    from forgeai.runner import GenericAgentRunner
    from forgeai.schemas import AgentConfig, OutputContract, RetrievalConfig, RunBudget, SystemPromptSections

    class _StaleDocumentChunk(BaseModel):
        chunk_id: str
        filename: str
        page_or_row: str
        text: str

    stale_chunk = _StaleDocumentChunk(
        chunk_id="policy.md::sec::c0",
        filename="policy.md",
        page_or_row="chunk 1",
        text="Eligible employees get 12 weeks of leave.",
    )
    assert not isinstance(stale_chunk, DocumentChunk)

    class _StaleRetriever:
        chunks = [stale_chunk]

        def retrieve(self, query, top_k=4, mode="hybrid"):
            return [stale_chunk]

    class _StaticLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.enforce_budget = False

        def chat(self, messages, temperature=0.2, tools=None, json_mode=False, max_tokens=2048):
            return SimpleNamespace(content="12 weeks [Source: policy.md].", tool_calls=None), 15, 5.0

    cfg = AgentConfig(
        agent_name="ReloadTest",
        description="Test",
        system_prompt=SystemPromptSections(role="r", instructions="i", guardrails="g", refusal_policy="p"),
        retrieval_config=RetrievalConfig(),
        output_contract=OutputContract(),
    )
    runner = GenericAgentRunner(
        config=cfg,
        docs_dir=str(tmp_path),
        llm=_StaticLLM(),
        chunks=[stale_chunk],  # type: ignore[list-item]
        retriever=_StaleRetriever(),  # type: ignore[arg-type]
    )
    trace = runner.run("How many weeks?")
    assert len(trace.retrieved_chunks) == 1
    assert isinstance(trace.retrieved_chunks[0], DocumentChunk)
    assert trace.retrieved_chunks[0].filename == "policy.md"


def test_qwen_thinking_empty_timeout_judge_fallback_and_error_formatting(monkeypatch) -> None:
    from types import SimpleNamespace

    import httpx
    import pytest

    from forgeai.llm import LLMClient, _should_disable_thinking, make_judge_client
    from forgeai.schemas import RunBudget
    from forgeai.ui_helpers import format_exception_message

    monkeypatch.setattr("forgeai.llm.time.sleep", lambda _: None)
    monkeypatch.delenv("FORGEAI_DISABLE_THINKING", raising=False)

    # 1. _should_disable_thinking covers qwen3, qwen4, nemotron-3 and respects env override
    assert _should_disable_thinking("qwen/qwen4-35b-a3b") is True
    assert _should_disable_thinking("qwen/qwen3-8b") is True
    assert _should_disable_thinking("nvidia/nemotron-3.5-bolt-e4b") is True
    assert _should_disable_thinking("qwen2.5:7b-instruct") is False
    monkeypatch.setenv("FORGEAI_DISABLE_THINKING", "0")
    assert _should_disable_thinking("qwen/qwen4-35b-a3b") is False
    monkeypatch.delenv("FORGEAI_DISABLE_THINKING", raising=False)

    # 2. Empty-string httpx.ReadTimeout("") retries and raises non-empty TimeoutError when exhausted
    class _EmptyTimeoutComp:
        def __init__(self, fail_count: int) -> None:
            self.calls = 0
            self.fail_count = fail_count

        def create(self, **kwargs):
            self.calls += 1
            if self.calls <= self.fail_count:
                raise httpx.ReadTimeout("")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="recovered", tool_calls=None))],
                usage=SimpleNamespace(total_tokens=9),
            )

    llm_ok = LLMClient(model="qwen/qwen4-35b-a3b", budget=RunBudget(max_tokens=10000))
    ok_comp = _EmptyTimeoutComp(fail_count=1)
    llm_ok.client = SimpleNamespace(chat=SimpleNamespace(completions=ok_comp))
    msg, tokens, _ = llm_ok.chat([{"role": "user", "content": "hi"}])
    assert msg.content == "recovered" and tokens == 9 and ok_comp.calls == 2

    llm_fail = LLMClient(model="qwen/qwen4-35b-a3b", timeout=30, budget=RunBudget(max_tokens=10000))
    fail_comp = _EmptyTimeoutComp(fail_count=5)
    llm_fail.client = SimpleNamespace(chat=SimpleNamespace(completions=fail_comp))
    with pytest.raises(TimeoutError, match="timed out after 30s"):
        llm_fail.chat([{"role": "user", "content": "hi"}])
    assert fail_comp.calls == 3

    # 3. make_judge_client sets fallback_model and falls back to primary model on HTTP 410
    monkeypatch.setenv("FORGEAI_JUDGE_MODEL", "meta/llama-3.3-70b-instruct")
    base_llm = LLMClient(model="qwen/qwen4-35b-a3b", api_key="k", budget=RunBudget(max_tokens=10000))
    judge_llm = make_judge_client(base_llm)
    assert judge_llm.model == "meta/llama-3.3-70b-instruct"
    assert judge_llm.fallback_model == "qwen/qwen4-35b-a3b"

    seen_models: list[str] = []
    seen_extra: list[object] = []

    class _RetiredJudgeComp:
        def create(self, **kwargs):
            seen_models.append(kwargs["model"])
            seen_extra.append(kwargs.get("extra_body"))
            if kwargs["model"] == "meta/llama-3.3-70b-instruct":
                raise RuntimeError("Error code: 410")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="fallback ok", tool_calls=None))],
                usage=SimpleNamespace(total_tokens=11),
            )

    judge_llm.client = SimpleNamespace(chat=SimpleNamespace(completions=_RetiredJudgeComp()))
    j_msg, j_tokens, _ = judge_llm.chat([{"role": "user", "content": "judge"}])
    assert j_msg.content == "fallback ok" and j_tokens == 11
    assert seen_models == ["meta/llama-3.3-70b-instruct", "qwen/qwen4-35b-a3b"]
    assert seen_extra[1] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert judge_llm.model == "qwen/qwen4-35b-a3b"
    assert judge_llm.fallback_model is None
    monkeypatch.delenv("FORGEAI_JUDGE_MODEL", raising=False)

    # 4. format_exception_message never returns empty text
    assert format_exception_message(TimeoutError()) == "TimeoutError"
    chained = RuntimeError()
    chained.__cause__ = ValueError("boom")
    assert format_exception_message(chained) == "RuntimeError: boom"
    empty_chained = RuntimeError()
    empty_chained.__cause__ = TimeoutError()
    assert format_exception_message(empty_chained) == "RuntimeError (caused by TimeoutError)"
    assert format_exception_message(ValueError("bad input")) == "bad input"


def test_evaluate_agent_on_case_runs_on_main_thread_and_preserves_order(tmp_path: Path) -> None:
    import threading
    import time
    from types import SimpleNamespace

    from forgeai.llm import LLMClient
    from forgeai.optimizer import evaluate_agent
    from forgeai.schemas import (
        AgentConfig,
        EvalCase,
        EvalSet,
        FactCheck,
        OutputContract,
        RetrievalConfig,
        RunBudget,
        SystemPromptSections,
    )

    (tmp_path / "policy.txt").write_text("Policy rule applies.", encoding="utf-8")
    cfg = AgentConfig(
        agent_name="ThreadTest",
        description="Test main-thread progress callbacks",
        system_prompt=SystemPromptSections(role="r", instructions="i", guardrails="g", refusal_policy="p"),
        retrieval_config=RetrievalConfig(),
        output_contract=OutputContract(),
    )
    eval_set = EvalSet(
        agent_name="ThreadTest",
        cases=[
            EvalCase(
                id=f"c{i}",
                category="answerable",
                question=f"Question {i}?",
                expected_source_docs=["policy.txt"],
                expected_facts=["Policy rule applies."],
            )
            for i in range(1, 5)
        ],
    )

    class _StaggeredLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.enforce_budget = False

        def chat(self, messages, temperature=0.2, tools=None, json_mode=False, max_tokens=2048):
            user_text = str(messages[-1]["content"])
            for idx, delay in ((1, 0.08), (2, 0.05), (3, 0.02), (4, 0.0)):
                if f"Question {idx}?" in user_text:
                    time.sleep(delay)
                    break
            return SimpleNamespace(content="Policy rule applies. [Source: policy.txt]", tool_calls=None), 10, 5.0

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            return response_model.model_validate(
                {
                    "refused": False,
                    "fact_checks": [FactCheck(fact="Policy rule applies.", present=True)],
                    "grounded": True,
                    "ungrounded_claim": "",
                }
            )

    main_tid = threading.current_thread().ident
    callback_tids: list[int | None] = []
    callback_counts: list[int] = []

    def _on_case(completed: int, total: int, case_id: str) -> None:
        callback_tids.append(threading.current_thread().ident)
        callback_counts.append(completed)

    results = evaluate_agent(cfg, eval_set, str(tmp_path), _StaggeredLLM(), on_case=_on_case, max_workers=4)
    assert callback_tids == [main_tid] * 4
    assert callback_counts == [1, 2, 3, 4]
    assert [r.case_id for r in results] == ["c1", "c2", "c3", "c4"]


def test_optimizer_reuses_retrieval_index_and_eval_gen_main_thread_progress(
    tmp_path: Path, monkeypatch
) -> None:
    import threading
    from types import SimpleNamespace

    from forgeai.eval_gen import generate_and_validate_eval_set
    from forgeai.llm import LLMClient
    from forgeai.optimizer import run_optimization_loop
    from forgeai.schemas import (
        AgentConfig,
        EvalCase,
        EvalSet,
        FactCheck,
        FactValidationResult,
        OutputContract,
        RetrievalConfig,
        RunBudget,
        SystemPromptSections,
    )

    (tmp_path / "a.md").write_text("# Section A\nAlpha policy value is 42.", encoding="utf-8")
    (tmp_path / "b.md").write_text("# Section B\nBeta fee is 100.", encoding="utf-8")

    # 1. Verify run_optimization_loop caches retrieval index when chunk_size/overlap stay constant
    # and rebuilds once when retrieval_config changes.
    import forgeai.optimizer as opt_mod

    orig_chunk_corpus = opt_mod.chunk_corpus
    chunk_calls: list[tuple[int, int]] = []

    def _counting_chunk_corpus(docs_dir: str, chunk_size: int = 650, chunk_overlap: int = 120):
        chunk_calls.append((chunk_size, chunk_overlap))
        return orig_chunk_corpus(docs_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    monkeypatch.setattr(opt_mod, "chunk_corpus", _counting_chunk_corpus)

    cfg = AgentConfig(
        agent_name="CacheOpt",
        description="Index reuse test",
        system_prompt=SystemPromptSections(role="r", instructions="orig", guardrails="g", refusal_policy="p"),
        retrieval_config=RetrievalConfig(chunk_size=500, chunk_overlap=50, top_k=3),
        output_contract=OutputContract(),
    )
    eval_set = EvalSet(
        agent_name="CacheOpt",
        cases=[
            EvalCase(
                id="c1",
                category="answerable",
                question="What is alpha policy value?",
                expected_source_docs=["a.md"],
                expected_facts=["42"],
            )
        ],
    )

    class _OptMockLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.enforce_budget = False
            self.patched = False

        def chat(self, messages, temperature=0.2, tools=None, json_mode=False, max_tokens=2048):
            if self.patched:
                return SimpleNamespace(content="42 [Source: a.md]", tool_calls=None), 10, 1.0
            return SimpleNamespace(content="unknown [Source: a.md]", tool_calls=None), 10, 1.0

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            name = response_model.__name__
            if name == "_PromptSectionPatch":
                self.patched = True
                return response_model.model_validate({"updated_text": "patched", "reason": "fix"})
            if name == "_JudgeRubricOutput":
                return response_model.model_validate(
                    {
                        "refused": False,
                        "fact_checks": [FactCheck(fact="42", present=self.patched)],
                        "grounded": True,
                        "ungrounded_claim": "",
                    }
                )
            raise ValueError(name)

    final_cfg, sc = run_optimization_loop(cfg, eval_set, str(tmp_path), _OptMockLLM(), max_iterations=2)
    assert final_cfg.system_prompt.instructions == "patched"
    assert sc.final_pass_rate == 1.0
    assert chunk_calls == [(500, 50)]

    # Now simulate a retrieval_miss patch that bumps chunk_size -> should rebuild once
    chunk_calls.clear()

    class _MissMockLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.enforce_budget = False

        def chat(self, messages, temperature=0.2, tools=None, json_mode=False, max_tokens=2048):
            return SimpleNamespace(content="answer", tool_calls=None), 10, 1.0

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            return response_model.model_validate(
                {
                    "refused": False,
                    "fact_checks": [FactCheck(fact="42", present=False)],
                    "grounded": True,
                    "ungrounded_claim": "",
                }
            )

    miss_eval = EvalSet(
        agent_name="CacheOpt",
        cases=[
            EvalCase(
                id="c_miss",
                category="answerable",
                question="What is beta?",
                expected_source_docs=["nonexistent.md"],
                expected_facts=["42"],
            )
        ],
    )
    run_optimization_loop(cfg, miss_eval, str(tmp_path), _MissMockLLM(), max_iterations=1)
    assert len(chunk_calls) == 2
    assert chunk_calls[0] == (500, 50)
    assert chunk_calls[1] == (650, 50)

    # 2. Verify generate_and_validate_eval_set with max_workers=4 invokes progress_cb on main thread
    # and preserves category order (answerable, refusal, edge_multi_doc, edge_ambiguous, tool_use).
    class _EvalGenMockLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.enforce_budget = False

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            name = response_model.__name__
            if name == "_SingleQA":
                return response_model.model_validate(
                    {"question": "What is the value?", "expected_facts": ["Alpha policy value is 42."], "rationale": "r"}
                )
            if name == "_RefusalList":
                return response_model.model_validate(
                    {"questions": [f"Out of scope {i}?" for i in range(1, 6)]}
                )
            if name == "_RefusalValidityBatch":
                return response_model.model_validate(
                    {
                        "results": [
                            {"question": f"Out of scope {i}?", "truly_out_of_scope": True, "reason": "ok"}
                            for i in range(1, 6)
                        ]
                    }
                )
            if name == "_FactSupportBatch":
                return response_model.model_validate(
                    {
                        "results": [
                            FactValidationResult(fact="Alpha policy value is 42.", supported=True, answers_question=True)
                        ]
                    }
                )
            raise ValueError(name)

    req = RequirementsDoc(
        brief="Answer lab policy and compute fees.",
        agent_name="OrderBot",
        scope="Lab policy",
        audience="Users",
        tone="Clear",
        must_answer_topics=["Alpha policy"],
    )
    main_tid = threading.current_thread().ident
    cb_tids: list[int | None] = []
    cb_msgs: list[str] = []

    def _on_prog(frac: float, msg: str) -> None:
        cb_tids.append(threading.current_thread().ident)
        cb_msgs.append(msg)

    val_set, _, _ = generate_and_validate_eval_set(
        requirements=req,
        docs_dir=str(tmp_path),
        llm=_EvalGenMockLLM(),
        min_cases=20,
        selected_tools=["current_date"],
        max_workers=4,
        progress_cb=_on_prog,
    )
    assert cb_tids and all(tid == main_tid for tid in cb_tids)
    assert any("Generating answerable case" in m for m in cb_msgs)
    assert any("Validating eval cases" in m for m in cb_msgs)
    cats = [c.category for c in val_set.cases]
    assert cats[:10] == ["answerable"] * 10
    assert cats[10:15] == ["refusal"] * 5
    assert cats[15:18] == ["edge_multi_doc"] * 3
    assert cats[18:20] == ["edge_ambiguous"] * 2
    assert cats[20:] == ["tool_use"]


def test_streamlit_entrypoint_auto_reloads_only_on_source_change(tmp_path: Path, monkeypatch) -> None:
    import importlib
    import os
    import sys
    import time

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import streamlit_app

    pkg_dir = tmp_path / "tmp_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    mod_file = pkg_dir / "mod.py"
    mod_file.write_text("VALUE = 1\n", encoding="utf-8")

    monkeypatch.syspath_prepend(str(tmp_path))
    cache_cleared = 0

    def _clear_cache() -> None:
        nonlocal cache_cleared
        cache_cleared += 1

    try:
        reloaded1 = streamlit_app._ensure_fresh_forgeai_modules(
            pkg_dir, pkg_name="tmp_pkg", clear_cache_fn=_clear_cache
        )
        mod_before = importlib.import_module("tmp_pkg.mod")
        assert reloaded1 is False
        assert cache_cleared == 0
        assert mod_before.VALUE == 1

        # Second call with unchanged files: no reload, identical module object
        reloaded2 = streamlit_app._ensure_fresh_forgeai_modules(
            pkg_dir, pkg_name="tmp_pkg", clear_cache_fn=_clear_cache
        )
        assert reloaded2 is False
        assert cache_cleared == 0
        assert sys.modules["tmp_pkg.mod"] is mod_before

        # Modify source & bump mtime: triggers full reload and cache clear
        mod_file.write_text("VALUE = 2\n", encoding="utf-8")
        future_ts = time.time() + 10.0
        os.utime(mod_file, (future_ts, future_ts))

        reloaded3 = streamlit_app._ensure_fresh_forgeai_modules(
            pkg_dir, pkg_name="tmp_pkg", clear_cache_fn=_clear_cache
        )
        mod_after = importlib.import_module("tmp_pkg.mod")
        assert reloaded3 is True
        assert cache_cleared == 1
        assert mod_after.VALUE == 2
        assert sys.modules["tmp_pkg.mod"] is not mod_before
    finally:
        for mod_name in list(sys.modules):
            if mod_name == "tmp_pkg" or mod_name.startswith("tmp_pkg."):
                sys.modules.pop(mod_name, None)


def test_select_tools_blocks_contradictory_justifications_and_unrequested_weather() -> None:
    from forgeai.generator import select_tools
    from forgeai.llm import LLMClient
    from forgeai.schemas import CorpusManifest, DocProfile, RunBudget

    manifest = CorpusManifest(
        docs_dir="./docs",
        total_files=1,
        documents=[
            DocProfile(
                filename="lab_equipment_catalog.csv",
                file_type="csv",
                title="Lab Equipment Catalog",
                word_count=50,
                csv_columns=["asset_id", "hourly_fee_usd"],
                csv_row_count=6,
            )
        ],
    )
    lab_req = RequirementsDoc(
        brief="Answer lab safety policy, look up equipment fees from CSV, calculate totals, check today's date.",
        agent_name="LabBot",
        scope="Lab policy, CSV lookup, fee math, current date",
        audience="Students",
        tone="Helpful",
        must_answer_topics=["Equipment fees"],
        tool_supported_capabilities=["csv_lookup", "calculator", "current_date"],
    )

    class _ContradictoryAuditLLM(LLMClient):
        def __init__(self, weather_justification: str) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.enforce_budget = False
            self._wx_just = weather_justification

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            return response_model.model_validate(
                {
                    "decisions": [
                        {"name": "csv_lookup", "needed": True, "justification": "CSV catalog lookup requested."},
                        {"name": "calculator", "needed": True, "justification": "Fee totals requested."},
                        {"name": "open_meteo_weather", "needed": True, "justification": self._wx_just},
                        {"name": "current_date", "needed": True, "justification": "Today's date requested."},
                    ]
                }
            )

    # 1. Contradictory justification ("unnecessary" with needed=True) drops open_meteo_weather
    sel1 = select_tools(
        lab_req,
        manifest,
        _ContradictoryAuditLLM("The brief makes no mention of weather; this tool is unnecessary."),
    )
    assert [t.name for t in sel1] == ["csv_lookup", "calculator", "current_date"]

    # 2. Even a positive justification cannot attach open_meteo_weather when brief doesn't ask for weather
    sel2 = select_tools(
        lab_req,
        manifest,
        _ContradictoryAuditLLM("Useful for general weather lookups."),
    )
    assert [t.name for t in sel2] == ["csv_lookup", "calculator", "current_date"]

    # 3. Explicitly requested weather keeps open_meteo_weather
    wx_req = lab_req.model_copy(
        update={
            "brief": lab_req.brief + " Also check live weather forecasts for outdoor drone tests.",
            "tool_supported_capabilities": [*lab_req.tool_supported_capabilities, "open_meteo_weather"],
        }
    )
    sel3 = select_tools(
        wx_req,
        manifest,
        _ContradictoryAuditLLM("Live weather forecasts requested for outdoor drone tests."),
    )
    assert "open_meteo_weather" in [t.name for t in sel3]


def test_tool_use_eval_gen_includes_clarifying_rules() -> None:
    from forgeai.eval_gen import _generate_tool_use_cases
    from forgeai.llm import LLMClient
    from forgeai.schemas import ClarifyingQA, RunBudget

    seen_prompts: list[str] = []

    class _PromptCaptureLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.enforce_budget = False

        def structured_chat(self, messages, response_model, temperature=0.0, max_retries=2):
            seen_prompts.append(str(messages[-1]["content"]))
            return response_model.model_validate(
                {
                    "question": "What is 3 hours on OMAX ProtoMAX Waterjet plus flat consumable fee?",
                    "expected_facts": ["3 * 55 + 35 = 200"],
                    "rationale": "flat consumable fee",
                }
            )

    req = RequirementsDoc(
        brief="Calculate lab equipment session totals.",
        agent_name="LabBot",
        scope="Lab equipment cost calculations",
        audience="Students",
        tone="Clear",
        clarifying_qa=[
            ClarifyingQA(
                question="Is consumable_fee_usd hourly or flat?",
                answer="Flat per-session fee; never multiply consumable_fee_usd by hours.",
            )
        ],
    )
    chunks = [
        DocumentChunk(
            chunk_id="cat::1",
            filename="lab_equipment_catalog.csv",
            page_or_row="rows 1-6",
            text="Row 1: OMAX ProtoMAX Waterjet | hourly_fee_usd: 55 | consumable_fee_usd: 35",
        )
    ]
    cases = _generate_tool_use_cases(chunks, ["calculator"], _PromptCaptureLLM(), requirements=req)
    assert len(cases) == 1
    assert "Clarifying Rules (MUST obey):" in seen_prompts[0]
    assert "Flat per-session fee; never multiply consumable_fee_usd by hours." in seen_prompts[0]


def test_runner_synthesizes_final_answer_after_max_tool_rounds(tmp_path: Path) -> None:
    import json
    from types import SimpleNamespace

    from forgeai.llm import LLMClient
    from forgeai.runner import GenericAgentRunner
    from forgeai.schemas import (
        AgentConfig,
        OutputContract,
        RetrievalConfig,
        RunBudget,
        SystemPromptSections,
        ToolSelection,
    )

    (tmp_path / "catalog.csv").write_text("item,fee\nwaterjet,55\n", encoding="utf-8")
    cfg = AgentConfig(
        agent_name="CalcLoopBot",
        description="Test forced synthesis after max_tool_rounds",
        system_prompt=SystemPromptSections(role="r", instructions="i", guardrails="g", refusal_policy="p"),
        selected_tools=[ToolSelection(name="calculator", justification="Compute totals")],
        retrieval_config=RetrievalConfig(),
        output_contract=OutputContract(),
    )

    class _LoopingToolLLM(LLMClient):
        def __init__(self) -> None:
            self.client = None  # type: ignore[assignment]
            self.budget = RunBudget()
            self.enforce_budget = False
            self.call_idx = 0

        def chat(self, messages, temperature=0.2, tools=None, json_mode=False, max_tokens=2048):
            self.call_idx += 1
            if tools:
                tc = SimpleNamespace(
                    id=f"tc_{self.call_idx}",
                    function=SimpleNamespace(
                        name="calculator",
                        arguments=json.dumps({"expression": "4 * 55"}),
                    ),
                )
                return SimpleNamespace(content="", tool_calls=[tc]), 10, 1.0
            assert "Tool calls are complete." in str(messages[-1]["content"])
            return (
                SimpleNamespace(
                    content="<think>final math</think>\nTotal cost is $211 [Source: catalog.csv].",
                    tool_calls=None,
                ),
                12,
                1.0,
            )

    runner = GenericAgentRunner(config=cfg, docs_dir=str(tmp_path), llm=_LoopingToolLLM())
    trace = runner.run("Calculate total cost", max_tool_rounds=2)
    assert len(trace.tool_calls) == 2
    assert trace.answer == "Total cost is $211 [Source: catalog.csv]."
    assert "catalog.csv" in trace.cited_sources


def test_security_redaction_url_creds_upload_validation_and_session_id(monkeypatch) -> None:
    import pytest

    from forgeai.ui_helpers import (
        format_exception_message,
        generate_session_id,
        redact_secrets,
        validate_endpoint_url,
        validate_uploaded_files,
    )

    monkeypatch.setenv("FORGEAI_API_KEY", "custom-secret-value-987654")
    raw = "Auth failed: Bearer abc.def.ghi nvapi-1234567890 sk-abcdef123456 gsk_9988776655 custom-secret-value-987654"
    scrubbed = redact_secrets(raw)
    for leak in ("abc.def.ghi", "nvapi-1234567890", "sk-abcdef123456", "gsk_9988776655", "custom-secret-value-987654"):
        assert leak not in scrubbed
    assert "nvapi-1234567890" not in format_exception_message(RuntimeError("Error nvapi-1234567890"))

    with pytest.raises(ValueError, match="embedded credentials"):
        validate_endpoint_url("https://user:pass@api.example.com/v1", hosted=True, resolve_dns=False)

    sid = generate_session_id()
    assert len(sid) == 24 and all(ch in "0123456789abcdef" for ch in sid)

    class _FakeUpload:
        def __init__(self, name: str, data: bytes) -> None:
            self.name = name
            self._data = data

        def getvalue(self) -> bytes:
            return self._data

    assert validate_uploaded_files([_FakeUpload("doc.md", b"hello")]) == [("doc.md", b"hello")]
    with pytest.raises(ValueError, match="Unsupported file type"):
        validate_uploaded_files([_FakeUpload("evil.exe", b"mz")])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_uploaded_files([_FakeUpload("doc.md", b"a"), _FakeUpload("doc.md", b"b")])
    with pytest.raises(ValueError, match="Too many uploaded files"):
        validate_uploaded_files([_FakeUpload(f"f{i}.txt", b"x") for i in range(21)])
    with pytest.raises(ValueError, match="per-file limit"):
        validate_uploaded_files([_FakeUpload("big.txt", b"x" * 10)], max_single_bytes=5)
    with pytest.raises(ValueError, match="Total upload size"):
        validate_uploaded_files(
            [_FakeUpload("a.txt", b"x" * 6), _FakeUpload("b.txt", b"y" * 6)],
            max_single_bytes=10,
            max_total_bytes=10,
        )


def test_ingestion_blocks_zip_bomb_and_xml_entities_and_calculator_bounds(tmp_path: Path) -> None:
    import zipfile

    import pytest

    from forgeai.ingestion import _MAX_XML_MEMBER_BYTES, _extract_docx_text

    # 1. XXE / DOCTYPE blocked in .docx
    xxe_docx = tmp_path / "xxe.docx"
    xxe_xml = b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]><w:document/>'
    with zipfile.ZipFile(xxe_docx, "w") as zf:
        zf.writestr("word/document.xml", xxe_xml)
    with pytest.raises(ValueError, match="DOCTYPE/ENTITY"):
        _extract_docx_text(xxe_docx)

    # 2. Oversized uncompressed XML blocked in .docx
    bomb_docx = tmp_path / "bomb.docx"
    with zipfile.ZipFile(bomb_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b"a" * (_MAX_XML_MEMBER_BYTES + 1024))
    with pytest.raises(ValueError, match="size limit"):
        _extract_docx_text(bomb_docx)

    # 3. Calculator rejects excessively long or complex expressions
    assert "maximum length" in execute_tool("calculator", {"expression": "1+" * 150 + "1"})
    assert "maximum complexity" in execute_tool("calculator", {"expression": "+".join(["1"] * 55)})


def test_hosted_session_isolation_prevents_cross_session_discovery_and_access(tmp_path: Path) -> None:
    import pytest

    from forgeai.ui_helpers import discover_built_agents, validate_safe_path

    demos = tmp_path / "demos" / "d1" / "output"
    sess_a = tmp_path / "output" / "sessions" / "sess_a"
    sess_b = tmp_path / "output" / "sessions" / "sess_b"
    for d in (demos, sess_a, sess_b):
        d.mkdir(parents=True)
        (d / "agent_config.json").write_text("{}", encoding="utf-8")

    allowed_read = [tmp_path / "demos", sess_a]
    discovered = [cfg_p for _, cfg_p, _ in discover_built_agents(allowed_read)]
    assert str((demos / "agent_config.json").resolve()) in discovered
    assert str((sess_a / "agent_config.json").resolve()) in discovered
    assert str((sess_b / "agent_config.json").resolve()) not in discovered

    with pytest.raises(ValueError, match="outside permitted directories"):
        validate_safe_path(str(sess_b / "agent_config.json"), allowed_read, must_exist=True)
