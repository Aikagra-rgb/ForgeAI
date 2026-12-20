"""Streamlit UI for building, reviewing, and running ForgeAI agents."""

from __future__ import annotations

import hmac
import os
import sys
import uuid
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import streamlit as st

from forgeai.ingestion import HybridRetriever, chunk_corpus, profile_corpus
from forgeai.interviewer import probe_intake, run_intake_interview, synthesize_requirements
from forgeai.llm import LLMClient
from forgeai.pipeline import run_baseline_comparison, run_factory, run_regression
from forgeai.runner import GenericAgentRunner
from forgeai.schemas import AgentConfig, ClarifyingQA, DocumentChunk, RequirementsDoc, Scorecard
from forgeai.ui_helpers import (
    ALLOWED_BRIEF_EXTENSIONS,
    MAX_BRIEF_CHARS,
    MAX_CHAT_CHARS,
    build_artifact_bundle_zip,
    compute_input_fingerprint,
    discover_built_agents,
    docs_signature,
    format_chat_markdown,
    format_exception_message,
    generate_session_id,
    is_hosted_mode,
    log_security_event,
    prune_old_sessions,
    safe_filename,
    validate_endpoint_url,
    validate_safe_path,
    validate_uploaded_files,
)

# Bridge Streamlit Cloud secrets (if present) into environment variables for LLMClient
for _secret_key in (
    "FORGEAI_BASE_URL",
    "FORGEAI_API_KEY",
    "FORGEAI_MODEL",
    "FORGEAI_MAX_TOKENS",
    "FORGEAI_MAX_LATENCY_SECONDS",
    "FORGEAI_TIMEOUT_SECONDS",
    "FORGEAI_CONCURRENCY",
    "FORGEAI_JUDGE_MODEL",
    "FORGEAI_JUDGE_BASE_URL",
    "FORGEAI_JUDGE_API_KEY",
    "FORGEAI_EMBEDDING_MODEL",
    "FORGEAI_EMBEDDING_BATCH_SIZE",
    "FORGEAI_DISABLE_THINKING",
    "FORGEAI_HOSTED_MODE",
    "FORGEAI_ACCESS_TOKEN",
    "FORGEAI_MAX_SESSION_BUILDS",
    "FORGEAI_MAX_SESSION_ANALYZES",
    "FORGEAI_MAX_SESSION_CHATS",
):
    if _secret_key not in os.environ:
        try:
            if _secret_key in st.secrets:
                os.environ[_secret_key] = str(st.secrets[_secret_key])
        except Exception:
            pass


@st.cache_resource(show_spinner=False, max_entries=8, ttl=3600)
def _get_cached_index(
    docs_dir: str,
    chunk_size: int,
    chunk_overlap: int,
    docs_sig: tuple[tuple[str, int], ...],
    embed_model: str = "",
    embed_base_url: str = "",
) -> tuple[list[DocumentChunk], HybridRetriever]:
    """Cache document chunks and retrieval index across chat turns without retaining LLMClient."""
    del docs_sig
    chunks = chunk_corpus(docs_dir=docs_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if embed_model:
        temp_llm = LLMClient(base_url=embed_base_url or None, enforce_budget=False)
        retriever = HybridRetriever(
            chunks,
            embed_fn=lambda texts, input_type="passage": temp_llm.embed(
                texts,
                model=embed_model,
                input_type=input_type,
            ),
        )
        retriever._embed_fn = None
        return chunks, retriever
    return chunks, HybridRetriever(chunks)


def main() -> None:
    """Render the ForgeAI Streamlit application."""
    st.set_page_config(page_title="ForgeAI — The Agent That Builds Agents", layout="wide")
    st.title("ForgeAI — The Agent That Builds Agents")

    hosted_mode = is_hosted_mode()
    access_token = os.getenv("FORGEAI_ACCESS_TOKEN", "").strip()
    if access_token and not st.session_state.get("_access_granted"):
        st.info("This ForgeAI instance is protected. Enter the access token to continue.")
        supplied = st.text_input("Access token", type="password", key="forgeai_access_token_input").strip()
        if st.button("Unlock", type="primary", key="forgeai_access_unlock"):
            if supplied and hmac.compare_digest(supplied.encode("utf-8"), access_token.encode("utf-8")):
                st.session_state._access_granted = True
                st.rerun()
            log_security_event("failed_access_token")
            st.error("Invalid access token.")
        st.stop()

    if "session_id" not in st.session_state:
        st.session_state.session_id = generate_session_id()
    if hosted_mode:
        session_root = (Path("./output/sessions") / st.session_state.session_id).resolve()
        read_roots = [Path("./demos").resolve(), session_root]
        write_roots = [session_root]
    else:
        read_roots = [Path("./demos").resolve(), Path("./output").resolve()]
        write_roots = [Path("./output").resolve()]
    if hosted_mode and not st.session_state.get("_sessions_pruned"):
        prune_old_sessions(Path("./output/sessions"), max_age_hours=24.0)
        st.session_state._sessions_pruned = True

    def _resolve_user_path(raw_path: str, must_exist: bool = False, write: bool = False) -> Path:
        """Resolve user-supplied paths, enforcing workspace directory confinement in hosted mode."""
        if hosted_mode:
            roots = write_roots if write else read_roots
            return validate_safe_path(raw_path, roots, must_exist=must_exist)
        if not raw_path or not raw_path.strip():
            raise ValueError("Path cannot be empty.")
        resolved = Path(raw_path).expanduser().resolve()
        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"Path not found: {raw_path}")
        return resolved

    with st.sidebar:
        st.header("LLM Endpoint")
        env_url = os.getenv("FORGEAI_BASE_URL", "http://localhost:11434/v1")
        env_model = os.getenv("FORGEAI_MODEL", "qwen2.5:7b-instruct")
        st.caption(f"Default endpoint: `{env_url}`  \nDefault model: `{env_model}`")
        with st.expander("Session override (optional)"):
            st.caption("Leave blank to use server `.env` / Streamlit Secrets. Overrides stay in your browser session only.")
            override_url = st.text_input("Base URL", value="", placeholder="https://integrate.api.nvidia.com/v1", key="llm_override_url").strip()
            override_model = st.text_input("Model", value="", placeholder="qwen/qwen4-35b-a3b", key="llm_override_model").strip()
            override_key = st.text_input("API Key", value="", type="password", key="llm_override_key").strip()
            if override_url:
                try:
                    validate_endpoint_url(override_url, hosted=hosted_mode)
                except ValueError as url_err:
                    st.warning(str(url_err))

    def _make_llm_client(enforce_budget: bool = True) -> LLMClient:
        """Create an LLMClient honoring optional session-only sidebar overrides."""
        validated_url = validate_endpoint_url(override_url, hosted=hosted_mode) if override_url else None
        return LLMClient(
            base_url=validated_url,
            api_key=override_key or None,
            model=override_model or None,
            enforce_budget=enforce_budget,
            follow_redirects=not (hosted_mode and bool(override_url)),
        )

    def _enforce_rate_limit(state_key: str, env_key: str, default_limit: int, label: str) -> None:
        if not hosted_mode or override_key:
            return
        limit = max(1, int(os.getenv(env_key, str(default_limit))))
        used = int(st.session_state.get(state_key, 0))
        if used >= limit:
            log_security_event("rate_limit_exceeded", bucket=state_key, used=used, limit=limit)
            raise RuntimeError(
                f"Hosted session limit reached ({limit} {label} per session). "
                "Supply your own API key in the sidebar override to continue."
            )
        st.session_state[state_key] = used + 1

    tab_factory, tab_chat, tab_regression, tab_baseline = st.tabs(
        ["1. Build Agent", "2. Run Agent", "3. Regression", "4. Factory vs Baseline"]
    )

    with tab_factory:
        st.subheader("Build from a brief and document folder")
        st.caption("Upload documents and paste or upload a brief, or use an existing local folder.")
        input_mode = st.radio("Input source", ["Upload files", "Use local paths"], horizontal=True)

        brief_text = ""
        uploaded_docs = []
        local_docs_dir = ""
        if input_mode == "Upload files":
            brief_upload = st.file_uploader(
                "Brief (.txt or .md, optional if typed below)",
                type=["txt", "md"],
                key="brief_upload",
            )
            uploaded_brief_text = (
                brief_upload.getvalue().decode("utf-8", errors="replace").strip()
                if brief_upload is not None
                else ""
            )
            typed_brief_text = st.text_area(
                "Or paste/type brief directly",
                value="",
                placeholder="Describe what the agent should answer, which calculations/tools it needs, and what it must refuse...",
                height=110,
                key="upload_brief_text",
            ).strip()
            if uploaded_brief_text and typed_brief_text:
                st.caption("Using uploaded brief file (clear the uploaded file to use the text box instead).")
            brief_text = uploaded_brief_text or typed_brief_text
            uploaded_docs = st.file_uploader(
                "Knowledge documents (.pdf, .csv, .tsv, .txt, .md, .docx, .xlsx, .json)",
                type=["pdf", "csv", "tsv", "txt", "md", "docx", "xlsx", "json"],
                accept_multiple_files=True,
                key="docs_upload",
            )
        else:
            brief_text = st.text_area(
                "Brief", value="I need an assistant that answers HR policy questions for shore staff.", height=110
            )
            local_docs_dir = st.text_input("Documents folder", value="./demos/hr_policy/docs")

        if "build_output_dir" not in st.session_state:
            st.session_state.build_output_dir = (
                f"./output/sessions/{st.session_state.session_id}"
                if hosted_mode
                else f"./output/review_run_{st.session_state.session_id}"
            )
        output_dir = st.text_input("Output artifacts folder", key="build_output_dir")
        col_opt1, col_opt2, col_opt3 = st.columns(3)
        tournament = col_opt1.checkbox("Run Prompt Tournament", value=False)
        interactive_intake = col_opt2.checkbox("Ask clarifying questions first (≤5)", value=False)
        max_iterations = int(
            col_opt3.number_input(
                "Max optimization iterations",
                min_value=1,
                max_value=5,
                value=1 if hosted_mode else 3,
                step=1,
                help="1 is recommended on Streamlit Cloud to finish reliably within hosted limits; 3 is default locally.",
            )
        )

        if "factory_finished" not in st.session_state:
            st.session_state.factory_finished = None
        if "pending_requirements" not in st.session_state:
            st.session_state.pending_requirements = None
        if "pending_probe" not in st.session_state:
            st.session_state.pending_probe = None
        if "pending_manifest" not in st.session_state:
            st.session_state.pending_manifest = None
        if "pending_input_fingerprint" not in st.session_state:
            st.session_state.pending_input_fingerprint = None
        if "build_inputs" not in st.session_state:
            st.session_state.build_inputs = None

        current_fingerprint = compute_input_fingerprint(
            input_mode=input_mode,
            brief_text=brief_text,
            output_dir=output_dir,
            uploaded_docs=uploaded_docs,
            local_docs_dir=local_docs_dir,
        )
        if (
            st.session_state.pending_input_fingerprint is not None
            and st.session_state.pending_input_fingerprint != current_fingerprint
        ):
            st.session_state.pending_requirements = None
            st.session_state.pending_probe = None
            st.session_state.pending_manifest = None
            st.session_state.build_inputs = None
            st.session_state.analyze_summary = None
            st.session_state.pending_input_fingerprint = None
            st.session_state.stale_draft_notice = True

        if st.session_state.get("stale_draft_notice"):
            st.warning(
                "Inputs changed since the last analysis — cleared the stale draft. "
                "Click **Analyze brief and prepare requirements** to analyze the current brief and documents."
            )

        if st.button("Analyze brief and prepare requirements", type="primary"):
            st.session_state.stale_draft_notice = False
            try:
                out = _resolve_user_path(output_dir, must_exist=False, write=True)
                if input_mode == "Upload files":
                    if brief_upload is not None:
                        brief_name = safe_filename(brief_upload.name)
                        if Path(brief_name).suffix.lower() not in ALLOWED_BRIEF_EXTENSIONS:
                            raise ValueError("Brief file must be a .txt or .md file.")
                        if len(brief_upload.getvalue()) > 2 * 1024 * 1024:
                            raise ValueError("Brief file exceeds the 2 MB limit.")
                    if not brief_text:
                        raise ValueError("Upload a brief file or paste a brief in the text box first.")
                    if len(brief_text) > MAX_BRIEF_CHARS:
                        raise ValueError(f"Brief exceeds maximum length ({MAX_BRIEF_CHARS:,} characters).")
                    validated_files = validate_uploaded_files(uploaded_docs)
                    docs_dir = out / "input_documents" / uuid.uuid4().hex
                    docs_dir.mkdir(parents=True, exist_ok=True)
                    for filename, raw_bytes in validated_files:
                        (docs_dir / filename).write_bytes(raw_bytes)
                    (out / "input_brief.txt").write_text(brief_text, encoding="utf-8")
                else:
                    docs_dir = _resolve_user_path(local_docs_dir, must_exist=True)
                    if not brief_text.strip():
                        raise ValueError("Enter a brief.")
                    if len(brief_text) > MAX_BRIEF_CHARS:
                        raise ValueError(f"Brief exceeds maximum length ({MAX_BRIEF_CHARS:,} characters).")
                _enforce_rate_limit("session_analyzes_count", "FORGEAI_MAX_SESSION_ANALYZES", 10, "intake analyses")
                analyze_bar = st.progress(0.15, text="15% — Profiling documents...")
                manifest = profile_corpus(str(docs_dir))
                st.session_state.profile_warnings = manifest.warnings
                doc_names = [d.filename for d in manifest.documents]
                total_words = sum(d.word_count for d in manifest.documents)
                st.session_state.build_inputs = {
                    "brief": brief_text.strip(),
                    "docs_dir": str(docs_dir),
                    "output_dir": str(out),
                    "input_mode": input_mode,
                    "doc_names": doc_names,
                }
                st.session_state.pending_input_fingerprint = current_fingerprint
                st.session_state.factory_finished = None

                if interactive_intake:
                    analyze_bar.progress(
                        0.50,
                        text=f"50% — Profiled {len(manifest.documents)} files ({total_words:,} words). Generating clarifying questions...",
                    )
                    probe = probe_intake(brief=brief_text.strip(), manifest=manifest, llm=_make_llm_client())
                    analyze_bar.progress(1.0, text="100% — Clarifying questions ready!")
                    st.session_state.pending_probe = probe
                    st.session_state.pending_manifest = manifest
                    st.session_state.pending_requirements = None
                    st.session_state.analyze_summary = None
                else:
                    analyze_bar.progress(
                        0.45,
                        text=f"45% — Profiled {len(manifest.documents)} files ({total_words:,} words). Drafting requirements...",
                    )
                    requirements = run_intake_interview(
                        brief=brief_text.strip(), manifest=manifest, llm=_make_llm_client(), unattended=True
                    )
                    analyze_bar.progress(1.0, text="100% — Requirements ready for review!")
                    req_json = requirements.model_dump_json(indent=2)
                    st.session_state.pending_probe = None
                    st.session_state.pending_manifest = None
                    st.session_state.pending_requirements = req_json
                    st.session_state.requirements_checkpoint = req_json
                    st.session_state.analyze_summary = {
                        "files": doc_names,
                        "total_words": total_words,
                        "tool_caps": requirements.tool_supported_capabilities,
                        "gaps": [g.requested_topic for g in requirements.unsupported_gaps],
                    }
            except Exception as exc:
                st.error(f"Build failed: {format_exception_message(exc)}")

        for warn_msg in st.session_state.get("profile_warnings") or []:
            st.warning(warn_msg)

        if st.session_state.pending_probe is not None and st.session_state.pending_manifest is not None:
            probe = st.session_state.pending_probe
            manifest = st.session_state.pending_manifest
            inputs = st.session_state.build_inputs
            total_words = sum(d.word_count for d in manifest.documents)
            st.subheader("Interactive Intake — Clarifying Questions")
            st.caption("Answer any clarifying questions below (leave blank to use grounded defaults), then draft the requirements JSON.")
            st.info(
                f"**Brief:** {inputs['brief']}  \n"
                f"**Documents ({len(inputs['doc_names'])}):** {', '.join(inputs['doc_names'])} · {total_words:,} words  \n"
                f"**Initial gaps detected:** {[g.requested_topic for g in probe.unsupported_gaps] or ['none']}"
            )
            answers: list[str] = []
            for idx, q in enumerate(probe.clarifying_questions[:5], start=1):
                ans = st.text_input(f"Q{idx}. {q}", key=f"intake_q_{idx}")
                answers.append(ans.strip())
            if st.button("Draft Requirements JSON from Answers", type="primary", key="synthesize_req_btn"):
                try:
                    if st.session_state.pending_input_fingerprint != current_fingerprint:
                        raise ValueError("Inputs changed — please re-run analysis.")
                    _enforce_rate_limit("session_analyzes_count", "FORGEAI_MAX_SESSION_ANALYZES", 10, "intake analyses")
                    qa_pairs = [
                        ClarifyingQA(
                            question=q,
                            answer=a or "Use conservative, document- and tool-grounded defaults.",
                        )
                        for q, a in zip(probe.clarifying_questions[:5], answers, strict=False)
                    ]
                    with st.spinner("Synthesizing structured requirements..."):
                        requirements = synthesize_requirements(
                            brief=inputs["brief"],
                            manifest=manifest,
                            probe=probe,
                            qa_pairs=qa_pairs,
                            llm=_make_llm_client(),
                        )
                    req_json = requirements.model_dump_json(indent=2)
                    st.session_state.pending_requirements = req_json
                    st.session_state.requirements_checkpoint = req_json
                    st.session_state.analyze_summary = {
                        "files": inputs["doc_names"],
                        "total_words": total_words,
                        "tool_caps": requirements.tool_supported_capabilities,
                        "gaps": [g.requested_topic for g in requirements.unsupported_gaps],
                    }
                    st.session_state.pending_probe = None
                    st.session_state.pending_manifest = None
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not draft requirements: {format_exception_message(exc)}")

        if st.session_state.pending_requirements:
            st.subheader("Human checkpoint")
            st.caption("Review or edit the structured requirements. The factory continues only after approval.")
            inputs = st.session_state.build_inputs or {}
            summary = st.session_state.get("analyze_summary")
            if summary:
                st.info(
                    f"**Brief being approved:** {inputs.get('brief', '')}  \n"
                    f"**Documents ({len(summary['files'])}):** {', '.join(summary['files'])} · "
                    f"{summary['total_words']:,} words  \n"
                    f"**Output folder:** `{inputs.get('output_dir', '')}`  \n"
                    f"**Tool capabilities detected:** {summary['tool_caps'] or ['none']}  \n"
                    f"**Unsupported gaps flagged:** {summary['gaps'] or ['none']}"
                )
            edited_requirements = st.text_area(
                "Requirements JSON",
                height=420, key="requirements_checkpoint",
            )
            if st.button("Approve requirements and build agent", type="primary", key="approve_requirements"):
                try:
                    if st.session_state.pending_input_fingerprint != current_fingerprint:
                        raise ValueError("Inputs changed since analysis. Re-analyze before building.")
                    _enforce_rate_limit("session_builds_count", "FORGEAI_MAX_SESSION_BUILDS", 3, "builds/evaluations")
                    approved = RequirementsDoc.model_validate_json(edited_requirements)
                    inputs = st.session_state.build_inputs
                    progress_bar = st.progress(0.0, text="Starting build...")
                    status_caption = st.empty()

                    def _update_build_progress(pct: float, msg: str) -> None:
                        clamped = max(0.0, min(1.0, pct))
                        progress_bar.progress(clamped, text=f"{int(clamped * 100)}% — {msg}")
                        status_caption.caption(msg)

                    cfg, scorecard, report_path = run_factory(
                        brief=inputs["brief"], docs_dir=inputs["docs_dir"], output_dir=inputs["output_dir"],
                        unattended=True, tournament=tournament, max_iterations=max_iterations,
                        requirements_override=approved,
                        llm=_make_llm_client(),
                        progress_bar_fn=_update_build_progress,
                    )
                    built_cfg_path = str(Path(inputs["output_dir"]) / "agent_config.json")
                    st.session_state.factory_finished = {
                        "config_path": built_cfg_path,
                        "docs_dir": inputs["docs_dir"], "report_path": str(report_path),
                        "agent_name": cfg.agent_name, "pass_rate": scorecard.final_pass_rate,
                        "passed": scorecard.passed_cases, "total": scorecard.total_cases,
                    }
                    st.session_state.chat_cfg_path = built_cfg_path
                    st.session_state.chat_docs_dir = inputs["docs_dir"]
                    st.session_state.regression_docs = inputs["docs_dir"]
                    st.session_state.regression_artifacts = inputs["output_dir"]
                    st.session_state.messages = []
                    st.session_state.pending_requirements = None
                    st.session_state.pending_probe = None
                    st.session_state.pending_manifest = None
                    st.session_state.pending_input_fingerprint = None
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not complete build: {format_exception_message(exc)}")

        result = st.session_state.factory_finished
        if result:
            st.success(
                f"Built {result['agent_name']} — {result['pass_rate']:.1%} "
                f"({result['passed']}/{result['total']} cases passed)"
            )
            st.caption(
                f"Loaded into Tab 2 (Run Agent): `{result['config_path']}` | Docs: `{result['docs_dir']}`"
            )
            out_folder = Path(result["config_path"]).parent
            dl_col1, dl_col2, dl_col3 = st.columns(3)
            bundle_bytes = build_artifact_bundle_zip(out_folder)
            if bundle_bytes:
                dl_col1.download_button(
                    "Download Agent Bundle (.zip)",
                    data=bundle_bytes,
                    file_name=f"{result['agent_name']}_bundle.zip",
                    mime="application/zip",
                    key="dl_bundle_zip",
                )
            if Path(result["config_path"]).is_file():
                dl_col2.download_button(
                    "Download agent_config.json",
                    data=Path(result["config_path"]).read_bytes(),
                    file_name="agent_config.json",
                    mime="application/json",
                    key="dl_agent_config",
                )
            if Path(result["report_path"]).is_file():
                dl_col3.download_button(
                    "Download final_report.md",
                    data=Path(result["report_path"]).read_bytes(),
                    file_name="final_report.md",
                    mime="text/markdown",
                    key="dl_final_report",
                )
            st.markdown(Path(result["report_path"]).read_text(encoding="utf-8"))

    with tab_chat:
        st.subheader("Generic Agent Chat Runner")
        if "chat_cfg_path" not in st.session_state:
            st.session_state.chat_cfg_path = "./demos/hr_policy/output/agent_config.json"
        if "chat_docs_dir" not in st.session_state:
            st.session_state.chat_docs_dir = "./demos/hr_policy/docs"

        discovered_agents = discover_built_agents(read_roots)
        agent_picker_map = {label: (cfg_p, docs_p) for label, cfg_p, docs_p in discovered_agents}
        picker_options = ["Custom path", *agent_picker_map.keys()]

        def _on_pick_agent() -> None:
            picked = st.session_state.get("chat_agent_picker", "Custom path")
            if picked in agent_picker_map:
                cfg_p, docs_p = agent_picker_map[picked]
                st.session_state.chat_cfg_path = cfg_p
                if docs_p:
                    st.session_state.chat_docs_dir = docs_p
                st.session_state.messages = []

        st.selectbox(
            "Select built agent",
            options=picker_options,
            key="chat_agent_picker",
            on_change=_on_pick_agent,
        )
        cfg_path = st.text_input("agent_config.json", key="chat_cfg_path")
        chat_docs_dir = st.text_input("Documents folder for retrieval", key="chat_docs_dir")
        try:
            preview_cfg_path = _resolve_user_path(cfg_path, must_exist=True)
            preview_cfg = AgentConfig.model_validate_json(preview_cfg_path.read_text(encoding="utf-8"))
            enabled_tools = [t.name for t in preview_cfg.selected_tools] or ["none"]
            st.caption(f"Loaded agent: **{preview_cfg.agent_name}** | Enabled tools: `{enabled_tools}`")
        except Exception:
            st.caption("Enter a valid `agent_config.json` path to inspect the loaded agent.")
        chat_target = (cfg_path.strip(), chat_docs_dir.strip())
        if st.session_state.get("chat_target") != chat_target:
            st.session_state.chat_target = chat_target
            st.session_state.messages = []
        if "messages" not in st.session_state:
            st.session_state.messages = []
        if st.session_state.messages and st.button("Clear chat", key="clear_chat"):
            st.session_state.messages = []
            st.rerun()
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                display_text = format_chat_markdown(msg["content"]) if msg["role"] == "assistant" else msg["content"]
                st.markdown(display_text)
                if msg.get("meta"):
                    st.caption(msg["meta"])
                if msg.get("trace"):
                    with st.expander("Inspect trace (retrieved chunks & tool calls)"):
                        tdata = msg["trace"]
                        if tdata.get("tool_calls"):
                            st.markdown("**Tool Calls**")
                            for tc in tdata["tool_calls"]:
                                st.markdown(f"- `{tc['tool_name']}({tc['arguments']})`")
                                st.code(str(tc["result"])[:1200], language="json")
                        if tdata.get("chunks"):
                            st.markdown("**Retrieved Chunks**")
                            for ch in tdata["chunks"]:
                                st.markdown(f"- `{ch['filename']} | {ch['page_or_row']}`")
                                st.text(ch["text"][:600])
        if prompt := st.chat_input("Ask the generated agent a question..."):
            try:
                if len(prompt) > MAX_CHAT_CHARS:
                    raise ValueError(f"Message exceeds maximum length ({MAX_CHAT_CHARS:,} characters).")
                _enforce_rate_limit("session_chats_count", "FORGEAI_MAX_SESSION_CHATS", 40, "chat messages")
                cfg_file = _resolve_user_path(cfg_path, must_exist=True)
                resolved_docs_dir = _resolve_user_path(chat_docs_dir, must_exist=True)
                cfg = AgentConfig.model_validate_json(cfg_file.read_text(encoding="utf-8"))
                chat_llm = _make_llm_client(enforce_budget=False)
                embed_model = os.getenv("FORGEAI_EMBEDDING_MODEL", "").strip()
                if embed_model and override_key:
                    runner = GenericAgentRunner(
                        config=cfg,
                        docs_dir=str(resolved_docs_dir),
                        llm=chat_llm,
                    )
                else:
                    cache_args = {
                        "docs_dir": str(resolved_docs_dir),
                        "chunk_size": cfg.retrieval_config.chunk_size,
                        "chunk_overlap": cfg.retrieval_config.chunk_overlap,
                        "docs_sig": docs_signature(str(resolved_docs_dir)),
                        "embed_model": embed_model,
                        "embed_base_url": override_url or os.getenv("FORGEAI_BASE_URL", ""),
                    }
                    chunks, retriever = _get_cached_index(**cache_args)
                    if chunks and not isinstance(chunks[0], DocumentChunk):
                        _get_cached_index.clear()
                        chunks, retriever = _get_cached_index(**cache_args)
                    runner = GenericAgentRunner(
                        config=cfg,
                        docs_dir=str(resolved_docs_dir),
                        llm=chat_llm,
                        chunks=chunks,
                        retriever=retriever,
                    )
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ]
                with st.spinner("Retrieving & generating response..."):
                    trace = runner.run(prompt, history=history)
                tools_used = [tc.tool_name for tc in trace.tool_calls]
                meta = (
                    f"Sources: {trace.cited_sources or ['none']} | "
                    f"Tools: {tools_used or ['none']} | "
                    f"Latency: {trace.latency_ms:.0f} ms"
                )
                st.session_state.messages.extend(
                    [
                        {"role": "user", "content": prompt},
                        {
                            "role": "assistant",
                            "content": trace.answer,
                            "meta": meta,
                            "trace": {
                                "chunks": [
                                    {"filename": c.filename, "page_or_row": c.page_or_row, "text": c.text}
                                    for c in trace.retrieved_chunks
                                ],
                                "tool_calls": [
                                    {"tool_name": tc.tool_name, "arguments": tc.arguments, "result": tc.result}
                                    for tc in trace.tool_calls
                                ],
                            },
                        },
                    ]
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Could not run agent: {format_exception_message(exc)}")

    with tab_regression:
        st.subheader("Regression evaluation")
        st.caption("Rebuild an agent from the selected requirements and compare it against the saved eval set.")
        if "regression_docs" not in st.session_state:
            st.session_state.regression_docs = "./demos/hr_policy/docs"
        if "regression_artifacts" not in st.session_state:
            st.session_state.regression_artifacts = "./demos/hr_policy/output"
        regression_docs = st.text_input("Updated documents folder", key="regression_docs")
        regression_artifacts = st.text_input("Existing artifacts folder", key="regression_artifacts")
        if st.button("Run Regression"):
            try:
                reg_docs_path = _resolve_user_path(regression_docs, must_exist=True)
                reg_art_path = _resolve_user_path(regression_artifacts, must_exist=True)
                _enforce_rate_limit("session_builds_count", "FORGEAI_MAX_SESSION_BUILDS", 3, "builds/evaluations")
                reg_progress = st.progress(0.0, text="Starting regression evaluation...")
                reg_caption = st.empty()

                def _update_reg_progress(pct: float, msg: str) -> None:
                    clamped = max(0.0, min(1.0, pct))
                    reg_progress.progress(clamped, text=f"{int(clamped * 100)}% — {msg}")
                    reg_caption.caption(msg)

                scorecard = run_regression(
                    docs_dir=str(reg_docs_path),
                    artifacts_dir=str(reg_art_path),
                    llm=_make_llm_client(),
                    progress_bar_fn=_update_reg_progress,
                )
                baseline_path = reg_art_path / "scorecard.json"
                baseline_rate = None
                if baseline_path.exists():
                    try:
                        baseline_sc = Scorecard.model_validate_json(baseline_path.read_text(encoding="utf-8"))
                        baseline_rate = baseline_sc.final_pass_rate
                    except Exception:
                        baseline_rate = None

                c1, c2, c3, c4 = st.columns(4)
                if baseline_rate is not None:
                    delta_pct = (scorecard.final_pass_rate - baseline_rate) * 100.0
                    c1.metric("Baseline Pass Rate", f"{baseline_rate:.1%}")
                    c2.metric("Regression Pass Rate", f"{scorecard.final_pass_rate:.1%}", delta=f"{delta_pct:+.1f}%")
                else:
                    c1.metric("Baseline Pass Rate", "N/A")
                    c2.metric("Regression Pass Rate", f"{scorecard.final_pass_rate:.1%}")
                c3.metric("Passed", f"{scorecard.passed_cases}/{scorecard.total_cases}")
                c4.metric("Failed", f"{scorecard.failed_cases}/{scorecard.total_cases}")

                failed_rows = [
                    {
                        "Case ID": r.case_id,
                        "Category": r.category,
                        "Failure Type": r.failure_category or "unknown",
                        "Reason": r.failure_reason,
                    }
                    for r in scorecard.final_results
                    if not r.passed
                ]
                if failed_rows:
                    st.subheader(f"Detected Regressions / Failures ({len(failed_rows)})")
                    st.dataframe(failed_rows, use_container_width=True, hide_index=True)
                else:
                    st.success("All saved evaluation cases still pass on the updated documents!")

                with st.expander("Raw Regression Scorecard JSON"):
                    st.json(scorecard.model_dump(mode="json"))
            except Exception as exc:
                st.error(f"Regression failed: {format_exception_message(exc)}")

    with tab_baseline:
        st.subheader("Factory vs. Human Baseline")
        st.caption(
            "Compare a factory-generated agent against a hand-written baseline on the exact same saved eval_set.json."
        )
        baseline_cfg_path = st.text_input(
            "Hand-written baseline config",
            value="./demos/hr_policy/human_baseline_config.json",
            key="baseline_cfg_path",
        )
        baseline_docs_dir = st.text_input(
            "Documents folder",
            value="./demos/hr_policy/docs",
            key="baseline_docs_dir",
        )
        baseline_artifacts_dir = st.text_input(
            "Factory artifacts folder",
            value="./demos/hr_policy/output",
            key="baseline_artifacts_dir",
        )
        try:
            existing_comp: Path | None = _resolve_user_path(baseline_artifacts_dir, must_exist=False) / "baseline_comparison.md"
        except Exception:
            existing_comp = None
        if st.button("Run Factory vs. Human Baseline Comparison", type="primary", key="run_baseline_compare"):
            try:
                b_cfg_path = _resolve_user_path(baseline_cfg_path, must_exist=True)
                b_docs_path = _resolve_user_path(baseline_docs_dir, must_exist=True)
                b_art_path = _resolve_user_path(baseline_artifacts_dir, must_exist=True)
                _enforce_rate_limit("session_builds_count", "FORGEAI_MAX_SESSION_BUILDS", 3, "builds/evaluations")
                comp_bar = st.progress(0.0, text="Starting baseline comparison...")
                comp_caption = st.empty()

                def _update_comp_progress(pct: float, msg: str) -> None:
                    clamped = max(0.0, min(1.0, pct))
                    comp_bar.progress(clamped, text=f"{int(clamped * 100)}% — {msg}")
                    comp_caption.caption(msg)

                fac_sc, hum_sc, comp_report_path = run_baseline_comparison(
                    baseline_config_path=str(b_cfg_path),
                    docs_dir=str(b_docs_path),
                    artifacts_dir=str(b_art_path),
                    llm=_make_llm_client(),
                    progress_bar_fn=_update_comp_progress,
                )
                delta_pct = (fac_sc.final_pass_rate - hum_sc.final_pass_rate) * 100.0
                b1, b2, b3 = st.columns(3)
                b1.metric("Factory Pass Rate", f"{fac_sc.final_pass_rate:.1%}", delta=f"{delta_pct:+.1f}% vs Human")
                b2.metric("Human Baseline Pass Rate", f"{hum_sc.final_pass_rate:.1%}")
                b3.metric("Eval Cases", f"{fac_sc.total_cases}")
                st.markdown(comp_report_path.read_text(encoding="utf-8"))
            except Exception as exc:
                st.error(f"Baseline comparison failed: {format_exception_message(exc)}")
        elif existing_comp is not None and existing_comp.exists():
            st.info(f"Showing saved comparison report from `{existing_comp}`.")
            st.markdown(existing_comp.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
