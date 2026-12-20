"""Generic Agent Runner that executes any declarative AgentConfig."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

from forgeai.ingestion import HybridRetriever, chunk_corpus
from forgeai.llm import LLMClient
from forgeai.schemas import AgentConfig, AgentTrace, DocumentChunk, ToolCallTrace
from forgeai.tools import execute_tool, get_openai_tools

MAX_TOOL_OUTPUT_CHARS = 4000


def _extract_cited_sources(answer: str, retrieved: list[DocumentChunk]) -> list[str]:
    """Detect and normalize source filenames cited in the answer."""
    cited: set[str] = set()
    candidate_names = {c.filename for c in retrieved}
    candidate_by_lower = {name.lower(): name for name in candidate_names}
    answer_lower = answer.lower()

    for name in candidate_names:
        stem = name.rsplit(".", 1)[0]
        if name.lower() in answer_lower or stem.lower() in answer_lower:
            cited.add(name)

    # Catch explicit [Source: ...] patterns, splitting comma lists and stripping "| chunk N"
    for match in re.findall(r"\[Source:\s*([^\]]+)\]", answer, flags=re.IGNORECASE):
        for part in match.split(","):
            head = part.split("|", 1)[0].strip()
            if not head:
                continue
            cited.add(candidate_by_lower.get(head.lower(), head))
    return sorted(cited)


class GenericAgentRunner:
    """Runs any produced AgentConfig against a document folder."""

    def __init__(
        self,
        config: AgentConfig,
        docs_dir: str,
        llm: Optional[LLMClient] = None,
        chunks: Optional[list[DocumentChunk]] = None,
        retriever: Optional[HybridRetriever] = None,
        max_history_messages: int = 6,
    ) -> None:
        self.config = config
        self.docs_dir = docs_dir
        self.llm = llm or LLMClient()
        self.max_history_messages = max_history_messages
        if chunks is not None:
            self.chunks = chunks
        elif retriever is not None:
            self.chunks = retriever.chunks
        else:
            self.chunks = chunk_corpus(
                docs_dir=docs_dir,
                chunk_size=config.retrieval_config.chunk_size,
                chunk_overlap=config.retrieval_config.chunk_overlap,
            )
        if retriever is not None:
            self.retriever = retriever
        else:
            embed_fn = self.llm.embed if getattr(self.llm, "client", None) is not None else None
            self.retriever = HybridRetriever(self.chunks, embed_fn=embed_fn)
        self.selected_tool_names = [t.name for t in config.selected_tools]
        self.openai_tools = get_openai_tools(self.selected_tool_names)

    def _build_system_message(self) -> str:
        base = self.config.system_prompt.render()
        contract = self.config.output_contract
        contract_lines = [
            "## Output Contract",
            f"- Format: {contract.format}",
            f"- Citations required: {contract.require_citations} ({contract.citation_format})",
        ]
        for rule in contract.additional_rules:
            contract_lines.append(f"- {rule}")
        if self.selected_tool_names:
            contract_lines.append("")
            contract_lines.append("## Tool Usage Rules")
            if "calculator" in self.selected_tool_names:
                contract_lines.append(
                    "- Always invoke the `calculator` tool for any arithmetic, multiplication, percentage, or total; never rely on mental math."
                )
            if "csv_lookup" in self.selected_tool_names:
                contract_lines.append(
                    "- Use `csv_lookup` when looking up specific rows, tariffs, capacities, or coordinates in CSV tables."
                )
            if "open_meteo_weather" in self.selected_tool_names:
                contract_lines.append(
                    "- Use `open_meteo_weather` when live weather or forecasts are requested."
                )
            if "current_date" in self.selected_tool_names:
                contract_lines.append(
                    "- Use `current_date` when checking today's date or elapsed deadline windows."
                )
        return base + "\n\n" + "\n".join(contract_lines)

    def run(
        self,
        question: str,
        history: Optional[list[dict[str, str]]] = None,
        max_tool_rounds: int = 5,
    ) -> AgentTrace:
        """Answer a single user query using retrieval + only the configured tools."""
        t0 = time.perf_counter()
        query_embed_fn = (
            self.llm.embed
            if getattr(self.retriever, "_dense_matrix", None) is not None
            and getattr(self.llm, "client", None) is not None
            else None
        )
        if query_embed_fn is not None:
            retrieved = self.retriever.retrieve(
                query=question,
                top_k=self.config.retrieval_config.top_k,
                mode=self.config.retrieval_config.retrieval_mode,
                embed_fn=query_embed_fn,
            )
        else:
            retrieved = self.retriever.retrieve(
                query=question,
                top_k=self.config.retrieval_config.top_k,
                mode=self.config.retrieval_config.retrieval_mode,
            )

        context_blocks = [
            f"[Source: {c.filename} | {c.page_or_row}]\n{c.text}" for c in retrieved
        ]
        context_str = "\n\n---\n\n".join(context_blocks) if context_blocks else "(No matching document chunks retrieved.)"

        messages: list[dict[str, Any]] = [{"role": "system", "content": self._build_system_message()}]
        if history and self.max_history_messages > 0:
            messages.extend(history[-self.max_history_messages :])

        user_payload = (
            f"Retrieved Context:\n{context_str}\n\n"
            f"User Question:\n{question}\n\n"
            "Answer the current User Question directly and strictly based on the retrieved context and any tool outputs. "
            "Do not carry over unrelated numbers or items from previous chat turns unless the user explicitly refers to them. "
            "Carefully check numeric thresholds and exception clauses (such as 'unless', 'more than', or 'under'). "
            "Include exact units or currency stated in the documents or table headers, "
            "and write arithmetic in plain text using × instead of LaTeX \\(...\\) or \\[...\\]. "
            "Cite source filenames using [Source: <filename>]. "
            "If the retrieved context contains relevant facts, answer directly; "
            "only refuse when the question is out-of-scope or completely unsupported by the context."
        )
        messages.append({"role": "user", "content": user_payload})

        total_tokens = 0
        tool_traces: list[ToolCallTrace] = []
        final_answer = ""

        for round_idx in range(max_tool_rounds + 1):
            allow_tools = bool(self.openai_tools) and (round_idx < max_tool_rounds)
            if not allow_tools and tool_traces:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Tool calls are complete. Now write the final grounded answer to the User Question "
                            "using the retrieved context and tool results above, with [Source: <filename>] citations."
                        ),
                    }
                )
            msg, tokens, _ = self.llm.chat(
                messages=messages,
                temperature=0.1,
                tools=self.openai_tools if allow_tools else None,
            )
            total_tokens += tokens

            tool_calls = (getattr(msg, "tool_calls", None) or []) if allow_tools else []
            if not tool_calls:
                raw_content = re.sub(r"<think>[\s\S]*?</think>", "", msg.content or "", flags=re.IGNORECASE)
                final_answer = raw_content.strip()
                break

            # Append assistant tool-call message
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                fn_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                if fn_name not in self.selected_tool_names:
                    result = (
                        f"Tool '{fn_name}' is not enabled for this agent. "
                        f"Allowed tools: {self.selected_tool_names}"
                    )
                else:
                    result = execute_tool(fn_name, args, docs_dir=self.docs_dir)
                if len(result) > MAX_TOOL_OUTPUT_CHARS:
                    result = result[:MAX_TOOL_OUTPUT_CHARS] + "\n... [truncated]"
                tool_traces.append(
                    ToolCallTrace(tool_name=fn_name, arguments=args, result=result)
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        cited = _extract_cited_sources(final_answer, retrieved)
        normalized_retrieved = [
            c if isinstance(c, DocumentChunk) else DocumentChunk.model_validate(c.model_dump())
            for c in retrieved
        ]

        return AgentTrace(
            question=question,
            answer=final_answer,
            retrieved_chunks=normalized_retrieved,
            tool_calls=tool_traces,
            cited_sources=cited,
            latency_ms=latency_ms,
            tokens_used=total_tokens,
        )
