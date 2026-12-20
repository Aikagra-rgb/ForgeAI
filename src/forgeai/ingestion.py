"""Document profiling, chunking, and hybrid (BM25 + TF-IDF) retrieval."""

from __future__ import annotations

import csv
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Callable, Literal, Optional

import numpy as np
import pymupdf as fitz
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from forgeai.schemas import CorpusManifest, DocProfile, DocumentChunk
from forgeai.tools import detect_csv_delimiter

SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".tsv", ".txt", ".md", ".docx", ".xlsx", ".json"}
_MAX_XML_MEMBER_BYTES = 15 * 1024 * 1024
_MAX_ARCHIVE_XML_TOTAL_BYTES = 30 * 1024 * 1024
_MAX_XLSX_SHEETS = 50
_XML_ENTITY_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.I)


def _safe_read_zip_xml(
    zf: zipfile.ZipFile,
    member_name: str,
    remaining_budget: list[int],
) -> ET.Element:
    """Safely read and parse an XML member from a ZIP archive with size & entity-expansion guards."""
    info = zf.getinfo(member_name)
    if info.file_size > _MAX_XML_MEMBER_BYTES:
        raise ValueError(f"XML member '{member_name}' exceeds safe uncompressed size limit.")
    read_cap = min(_MAX_XML_MEMBER_BYTES, remaining_budget[0])
    if read_cap <= 0:
        raise ValueError("Archive exceeds safe uncompressed size limit.")
    with zf.open(member_name) as member:
        raw = member.read(read_cap + 1)
    if len(raw) > read_cap:
        raise ValueError(f"Archive member '{member_name}' exceeds safe uncompressed size limit.")
    remaining_budget[0] -= len(raw)
    if _XML_ENTITY_RE.search(raw):
        raise ValueError(f"XML DOCTYPE/ENTITY declarations are disallowed in '{member_name}'.")
    return ET.fromstring(raw)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _format_markdown_table(rows: list[list[str]]) -> str:
    """Format a 2D list of cells into a Markdown pipe table, dropping all-empty columns."""
    if len(rows) < 2:
        return ""
    col_count = max(len(r) for r in rows)
    if col_count < 2:
        return ""
    norm = [
        [str(r[i] if i < len(r) else "").replace("\n", " ").replace("|", "/").strip() for i in range(col_count)]
        for r in rows
    ]
    non_empty_cols = [c for c in range(col_count) if any(norm[r][c] for r in range(len(norm)))]
    if len(non_empty_cols) < 2:
        return ""
    trimmed = [[r[c] for c in non_empty_cols] for r in norm]
    header = "| " + " | ".join(trimmed[0]) + " |"
    sep = "| " + " | ".join("---" for _ in non_empty_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in trimmed[1:] if any(r)]
    if not body:
        return ""
    return "\n".join([header, sep, *body])


def _extract_pdf_pages(path: Path, extract_tables: Optional[bool] = None) -> list[tuple[str, str]]:
    """Return list of (page_label, text) for a PDF file, optionally extracting Markdown tables."""
    do_tables = (
        extract_tables
        if extract_tables is not None
        else (os.getenv("FORGEAI_PDF_TABLES", "0").strip().lower() in {"1", "true", "yes"})
    )
    pages: list[tuple[str, str]] = []
    with fitz.open(path) as doc:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            table_blocks: list[str] = []
            if do_tables and len(page.get_drawings()) >= 4:
                try:
                    finder = page.find_tables()
                    for tab in getattr(finder, "tables", []) or []:
                        raw_rows = tab.extract()
                        if raw_rows:
                            md_table = _format_markdown_table(
                                [[str(c or "") for c in row] for row in raw_rows]
                            )
                            if md_table:
                                table_blocks.append(f"[Extracted Table]\n{md_table}")
                except Exception:
                    pass
            if table_blocks:
                combined = f"{text}\n\n" + "\n\n".join(table_blocks) if text else "\n\n".join(table_blocks)
            else:
                combined = text
            if combined.strip():
                pages.append((f"page {idx}", combined.strip()))
    return pages


def _extract_docx_text(path: Path) -> str:
    """Extract paragraphs and tables from a .docx file using stdlib zipfile + XML."""
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        root = _safe_read_zip_xml(zf, "word/document.xml", [_MAX_ARCHIVE_XML_TOTAL_BYTES])

    body = root.find(f"{w_ns}body")
    if body is None:
        return ""

    def _para_text(p_el: ET.Element) -> str:
        chunks: list[str] = []
        for elem in p_el.iter():
            if elem.tag == f"{w_ns}t" and elem.text:
                chunks.append(elem.text)
            elif elem.tag == f"{w_ns}tab":
                chunks.append(" ")
            elif elem.tag == f"{w_ns}br":
                chunks.append("\n")
        return "".join(chunks).strip()

    blocks: list[str] = []
    for child in body:
        if child.tag == f"{w_ns}p":
            txt = _para_text(child)
            if txt:
                blocks.append(txt)
        elif child.tag == f"{w_ns}tbl":
            rows: list[list[str]] = []
            for tr in child.findall(f"{w_ns}tr"):
                row_cells: list[str] = []
                for tc in tr.findall(f"{w_ns}tc"):
                    cell_txt = " ".join(
                        t for p in tc.findall(f"{w_ns}p") if (t := _para_text(p))
                    )
                    row_cells.append(cell_txt)
                if any(row_cells):
                    rows.append(row_cells)
            md_tbl = _format_markdown_table(rows)
            if md_tbl:
                blocks.append(md_tbl)
    return "\n\n".join(blocks)


def _col_ref_to_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _extract_xlsx_sheets(path: Path) -> list[tuple[str, list[str], list[dict[str, str]]]]:
    """Extract sheets as (sheet_name, columns, rows) from a .xlsx file using stdlib zipfile + XML."""
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        xml_budget = [_MAX_ARCHIVE_XML_TOTAL_BYTES]
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = _safe_read_zip_xml(zf, "xl/sharedStrings.xml", xml_budget)
            for si in ss_root:
                if si.tag.endswith("}si") or si.tag == "si":
                    txt = "".join(
                        el.text or ""
                        for el in si.iter()
                        if el.tag.endswith("}t") or el.tag == "t"
                    )
                    shared_strings.append(txt)

        sheet_targets: list[tuple[str, str]] = []
        if "xl/workbook.xml" in names and "xl/_rels/workbook.xml.rels" in names:
            rels_root = _safe_read_zip_xml(zf, "xl/_rels/workbook.xml.rels", xml_budget)
            rel_map = {
                el.attrib.get("Id", ""): el.attrib.get("Target", "").lstrip("/")
                for el in rels_root
                if el.attrib.get("Id")
            }
            wb_root = _safe_read_zip_xml(zf, "xl/workbook.xml", xml_budget)
            for el in wb_root.iter():
                if el.tag.endswith("}sheet") or el.tag == "sheet":
                    sname = el.attrib.get("name", "Sheet")
                    rid = next(
                        (v for k, v in el.attrib.items() if k.endswith("}id") or k == "r:id"),
                        "",
                    )
                    target = rel_map.get(rid, "")
                    if target and not target.startswith("xl/"):
                        target = f"xl/{target}"
                    if target in names:
                        sheet_targets.append((sname, target))

        if not sheet_targets:
            for ws in sorted(n for n in names if re.match(r"xl/worksheets/sheet\d+\.xml$", n)):
                sheet_targets.append((Path(ws).stem, ws))

        sheets_out: list[tuple[str, list[str], list[dict[str, str]]]] = []
        for sname, target in sheet_targets[:_MAX_XLSX_SHEETS]:
            ws_root = _safe_read_zip_xml(zf, target, xml_budget)
            raw_rows: list[list[str]] = []
            for row_el in ws_root.iter():
                if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                    continue
                cells_by_col: dict[int, str] = {}
                next_col = 0
                for c_el in row_el:
                    if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                        continue
                    ref = c_el.attrib.get("r", "")
                    col_idx = _col_ref_to_index(ref) if any(ch.isalpha() for ch in ref) else next_col
                    next_col = col_idx + 1
                    ctype = c_el.attrib.get("t", "")
                    v_el = next((ch for ch in c_el if ch.tag.endswith("}v") or ch.tag == "v"), None)
                    is_el = next((ch for ch in c_el if ch.tag.endswith("}is") or ch.tag == "is"), None)
                    val = ""
                    if ctype == "s" and v_el is not None and v_el.text is not None:
                        try:
                            val = shared_strings[int(v_el.text)]
                        except (ValueError, IndexError):
                            val = v_el.text
                    elif ctype == "inlineStr" and is_el is not None:
                        val = "".join(
                            el.text or ""
                            for el in is_el.iter()
                            if el.tag.endswith("}t") or el.tag == "t"
                        )
                    elif ctype == "b" and v_el is not None:
                        val = "TRUE" if v_el.text == "1" else "FALSE"
                    elif v_el is not None and v_el.text is not None:
                        val = v_el.text
                    cells_by_col[col_idx] = val.strip()

                if cells_by_col and any(cells_by_col.values()):
                    max_c = max(cells_by_col.keys())
                    raw_rows.append([cells_by_col.get(i, "") for i in range(max_c + 1)])

            if not raw_rows:
                continue
            header_raw = raw_rows[0]
            columns = [
                h if h else f"col_{i + 1}"
                for i, h in enumerate(header_raw)
            ]
            dict_rows: list[dict[str, str]] = []
            for r in raw_rows[1:]:
                row_dict = {
                    columns[i]: (r[i] if i < len(r) else "")
                    for i in range(len(columns))
                }
                if any(v.strip() for v in row_dict.values()):
                    dict_rows.append(row_dict)
            sheets_out.append((sname, columns, dict_rows))

    return sheets_out


def _extract_json_text(path: Path) -> str:
    """Read a JSON file into structured, chunk-friendly text."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if isinstance(data, list) and data and all(isinstance(item, dict) for item in data):
        lines = []
        for idx, row in enumerate(data, start=1):
            parts = " | ".join(f"{k}: {v}" for k, v in row.items() if str(v).strip())
            lines.append(f"Row {idx}: {parts}")
        return "\n".join(lines)
    return json.dumps(data, indent=2, ensure_ascii=False)


def _extract_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    delimiter = detect_csv_delimiter(path)
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        raw_cols = list(reader.fieldnames or [])
        columns = [c.strip() for c in raw_cols]
        reader.fieldnames = columns
        rows = [
            {
                (k.strip() if isinstance(k, str) else str(k)): (
                    v.strip() if isinstance(v, str) else ("" if v is None else str(v))
                )
                for k, v in r.items()
                if k is not None
            }
            for r in reader
        ]
    return columns, rows


def _extract_text_headings(text: str) -> list[str]:
    headings: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            headings.append(stripped.lstrip("#").strip())
        elif len(stripped) < 80 and stripped.isupper() and len(stripped.split()) <= 10:
            headings.append(stripped)
        if len(headings) >= 12:
            break
    return headings


def _summarize_lines(text: str, max_bullets: int = 3) -> list[str]:
    bullets: list[str] = []
    for line in text.splitlines():
        clean = " ".join(line.split())
        if len(clean) >= 40 and not clean.startswith("#"):
            bullets.append(clean[:200] + ("..." if len(clean) > 200 else ""))
        if len(bullets) >= max_bullets:
            break
    return bullets


def profile_corpus(docs_dir: str) -> CorpusManifest:
    """Create a lightweight CorpusManifest for all supported documents in docs_dir."""
    base = Path(docs_dir)
    if not base.exists() or not base.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    files = sorted(
        p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    profiles: list[DocProfile] = []
    warnings: list[str] = []

    for path in files:
        rel_name = str(path.relative_to(base)).replace("\\", "/")
        ext = path.suffix.lower().lstrip(".")
        file_type: Literal["pdf", "csv", "txt", "md", "docx", "xlsx", "json"] = (
            "csv" if ext in {"csv", "tsv"} else ext  # type: ignore[assignment]
        )

        if file_type == "pdf":
            pages = _extract_pdf_pages(path, extract_tables=False)
            full_text = "\n".join(t for _, t in pages)
            words = full_text.split()
            if len(words) == 0:
                warnings.append(
                    f"'{rel_name}' extracted 0 words (may be image-only/scanned and require OCR)."
                )
            headings = _extract_text_headings(full_text)
            title = headings[0] if headings else path.stem.replace("_", " ").title()
            profiles.append(
                DocProfile(
                    filename=rel_name,
                    file_type="pdf",
                    title=title,
                    headings=headings,
                    summary_bullets=_summarize_lines(full_text),
                    word_count=len(words),
                )
            )
        elif file_type == "csv":
            columns, rows = _extract_csv_rows(path)
            profiles.append(
                DocProfile(
                    filename=rel_name,
                    file_type="csv",
                    title=path.stem.replace("_", " ").title(),
                    csv_columns=columns,
                    csv_row_count=len(rows),
                    csv_sample_rows=rows[:3],
                    word_count=sum(len(" ".join(str(v) for v in r.values()).split()) for r in rows),
                )
            )
        elif file_type == "xlsx":
            sheets = _extract_xlsx_sheets(path)
            all_rows = [r for _, _, srows in sheets for r in srows]
            cols = sheets[0][1] if sheets else []
            profiles.append(
                DocProfile(
                    filename=rel_name,
                    file_type="xlsx",
                    title=path.stem.replace("_", " ").title(),
                    headings=[s[0] for s in sheets],
                    csv_columns=cols,
                    csv_row_count=len(all_rows),
                    csv_sample_rows=all_rows[:3],
                    word_count=sum(len(" ".join(str(v) for v in r.values()).split()) for r in all_rows),
                )
            )
        elif file_type == "docx":
            full_text = _extract_docx_text(path)
            headings = _extract_text_headings(full_text)
            title = headings[0] if headings else path.stem.replace("_", " ").title()
            profiles.append(
                DocProfile(
                    filename=rel_name,
                    file_type="docx",
                    title=title,
                    headings=headings,
                    summary_bullets=_summarize_lines(full_text),
                    word_count=len(full_text.split()),
                )
            )
        elif file_type == "json":
            full_text = _extract_json_text(path)
            profiles.append(
                DocProfile(
                    filename=rel_name,
                    file_type="json",
                    title=path.stem.replace("_", " ").title(),
                    summary_bullets=_summarize_lines(full_text),
                    word_count=len(full_text.split()),
                )
            )
        else:
            full_text = path.read_text(encoding="utf-8", errors="replace")
            headings = _extract_text_headings(full_text)
            title = headings[0] if headings else path.stem.replace("_", " ").title()
            profiles.append(
                DocProfile(
                    filename=rel_name,
                    file_type=file_type,
                    title=title,
                    headings=headings,
                    summary_bullets=_summarize_lines(full_text),
                    word_count=len(full_text.split()),
                )
            )

    return CorpusManifest(
        docs_dir=str(base),
        total_files=len(profiles),
        documents=profiles,
        warnings=warnings,
    )


def _extract_heading_title(line: str) -> Optional[str]:
    """Return heading text if line is a Markdown or short ALL-CAPS heading."""
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("#"):
        title = stripped.lstrip("#").strip()
        return title or None
    if 3 <= len(stripped) <= 80 and stripped.isupper() and len(stripped.split()) <= 10 and any(c.isalpha() for c in stripped):
        return stripped
    return None


def _split_long_segment(segment: str, max_len: int, overlap: int) -> list[str]:
    """Split an oversized paragraph/sentence on sentence boundaries, then whitespace."""
    if len(segment) <= max_len:
        return [segment]

    # Try sentence-level grouping first
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", segment) if s.strip()]
    if len(sentences) > 1 and all(len(s) <= max_len for s in sentences):
        pieces: list[str] = []
        buf: list[str] = []
        buf_len = 0
        for sent in sentences:
            add_len = len(sent) + (1 if buf else 0)
            if buf and buf_len + add_len > max_len:
                pieces.append(" ".join(buf))
                carry: list[str] = []
                carry_len = 0
                for prev in reversed(buf):
                    if carry_len + len(prev) + (1 if carry else 0) <= overlap:
                        carry.insert(0, prev)
                        carry_len += len(prev) + (1 if carry else 0)
                    else:
                        break
                buf = carry + [sent]
                buf_len = sum(len(x) for x in buf) + max(0, len(buf) - 1)
            else:
                buf.append(sent)
                buf_len += add_len
        if buf:
            pieces.append(" ".join(buf))
        return pieces

    # Whitespace-snapping character fallback
    pieces = []
    start = 0
    n = len(segment)
    eff_overlap = min(overlap, max_len // 2)
    while start < n:
        end = min(start + max_len, n)
        if end < n:
            snap = segment.rfind(" ", start + max_len // 2, end)
            if snap > start:
                end = snap
        piece = segment[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        start = max(end - eff_overlap, start + 1)
    return pieces


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text on headings/paragraphs/sentences and propagate active section headings."""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    overlap = min(chunk_overlap, chunk_size // 2)

    # Parse into (active_heading, block_text) paragraphs, flushing on blank lines or headings
    blocks: list[tuple[Optional[str], str]] = []
    active_heading: Optional[str] = None
    para_lines: list[str] = []
    para_heading: Optional[str] = None

    def _flush_para() -> None:
        nonlocal para_lines
        if para_lines:
            joined = "\n".join(para_lines).strip()
            if joined:
                blocks.append((para_heading, joined))
            para_lines = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            _flush_para()
            continue
        heading = _extract_heading_title(line)
        if heading is not None:
            _flush_para()
            active_heading = heading
            para_heading = active_heading
            para_lines.append(line.strip())
        else:
            if not para_lines:
                para_heading = active_heading
            para_lines.append(line)
    _flush_para()

    # Expand oversized blocks into sentence/whitespace-snapped segments preserving heading
    segments: list[tuple[Optional[str], str]] = []
    for h, blk in blocks:
        if len(blk) <= chunk_size:
            segments.append((h, blk))
        else:
            for sub in _split_long_segment(blk, chunk_size, overlap):
                segments.append((h, sub))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    chunk_heading: Optional[str] = None

    def _emit_chunk() -> None:
        if not current_parts:
            return
        body = "\n\n".join(current_parts).strip()
        if not body:
            return
        if chunk_heading and chunk_heading.lower() not in body.lower():
            prefix = f"[Section: {chunk_heading[:80]}]\n"
            chunks.append(prefix + body)
        else:
            chunks.append(body)

    for seg_heading, seg_text in segments:
        add_len = len(seg_text) + (2 if current_parts else 0)
        if current_parts and current_len + add_len > chunk_size:
            _emit_chunk()
            # Carry trailing segments only within the same section heading
            carry: list[str] = []
            carry_len = 0
            if overlap > 0 and seg_heading == chunk_heading:
                for prev in reversed(current_parts):
                    if carry_len + len(prev) + (2 if carry else 0) <= overlap:
                        carry.insert(0, prev)
                        carry_len += len(prev) + (2 if carry else 0)
                    else:
                        break
            current_parts = carry + [seg_text]
            current_len = sum(len(x) for x in current_parts) + max(0, 2 * (len(current_parts) - 1))
            chunk_heading = seg_heading
        else:
            if not current_parts:
                chunk_heading = seg_heading
            elif seg_heading and not chunk_heading:
                chunk_heading = seg_heading
            current_parts.append(seg_text)
            current_len += add_len

    _emit_chunk()
    return chunks


def _append_tabular_chunks(
    chunks: list[DocumentChunk],
    rel_name: str,
    rows: list[dict[str, str]],
    chunk_size: int,
    sheet_prefix: str = "",
) -> None:
    """Buffer tabular rows into DocumentChunk instances shared by CSV/TSV and XLSX."""
    buffer: list[str] = []
    start_row = 1
    id_prefix = f"{rel_name}::{sheet_prefix}::" if sheet_prefix else f"{rel_name}::"
    label_prefix = f"{sheet_prefix} " if sheet_prefix else ""

    for r_idx, row in enumerate(rows, start=1):
        line = " | ".join(f"{k}: {v}" for k, v in row.items() if str(v).strip())
        buffer.append(f"Row {r_idx}: {line}")
        if sum(len(x) for x in buffer) >= chunk_size:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{id_prefix}rows_{start_row}_{r_idx}",
                    filename=rel_name,
                    page_or_row=f"{label_prefix}rows {start_row}-{r_idx}",
                    text="\n".join(buffer),
                )
            )
            buffer = []
            start_row = r_idx + 1
    if buffer:
        chunks.append(
            DocumentChunk(
                chunk_id=f"{id_prefix}rows_{start_row}_{len(rows)}",
                filename=rel_name,
                page_or_row=f"{label_prefix}rows {start_row}-{len(rows)}",
                text="\n".join(buffer),
            )
        )


def chunk_corpus(
    docs_dir: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    extract_pdf_tables: Optional[bool] = None,
) -> list[DocumentChunk]:
    """Load and chunk all supported documents in docs_dir."""
    base = Path(docs_dir)
    files = sorted(
        p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    chunks: list[DocumentChunk] = []

    for path in files:
        rel_name = str(path.relative_to(base)).replace("\\", "/")
        ext = path.suffix.lower()

        if ext == ".pdf":
            for page_label, page_text in _extract_pdf_pages(path, extract_tables=extract_pdf_tables):
                for idx, piece in enumerate(_split_text(page_text, chunk_size, chunk_overlap)):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{rel_name}::{page_label}::c{idx}",
                            filename=rel_name,
                            page_or_row=page_label,
                            text=piece,
                        )
                    )
        elif ext in {".csv", ".tsv"}:
            _, rows = _extract_csv_rows(path)
            _append_tabular_chunks(chunks, rel_name, rows, chunk_size)
        elif ext == ".xlsx":
            for sheet_name, _cols, rows in _extract_xlsx_sheets(path):
                _append_tabular_chunks(chunks, rel_name, rows, chunk_size, sheet_prefix=sheet_name)
        else:
            if ext == ".docx":
                text = _extract_docx_text(path)
            elif ext == ".json":
                text = _extract_json_text(path)
            else:
                text = path.read_text(encoding="utf-8", errors="replace")
            for idx, piece in enumerate(_split_text(text, chunk_size, chunk_overlap)):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{rel_name}::sec::c{idx}",
                        filename=rel_name,
                        page_or_row=f"chunk {idx + 1}",
                        text=piece,
                    )
                )

    return chunks


def _call_embed_fn(
    embed_fn: Callable[..., Optional[list[list[float]]]],
    texts: list[str],
    input_type: str,
) -> Optional[list[list[float]]]:
    """Invoke embed_fn passing input_type when supported, falling back to 1-arg callables."""
    try:
        return embed_fn(texts, input_type=input_type)
    except TypeError:
        return embed_fn(texts)


class HybridRetriever:
    """Offline-capable BM25 + TF-IDF (+ optional dense embedding) hybrid retriever with RRF."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embed_fn: Optional[Callable[..., Optional[list[list[float]]]]] = None,
    ) -> None:
        self.chunks = chunks
        self._embed_fn = embed_fn
        self._tokenized = [_tokenize(f"{c.filename} {c.text}") for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized) if chunks else None
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        if chunks:
            try:
                self._tfidf_matrix = self._vectorizer.fit_transform(
                    [f"{c.filename}\n{c.text}" for c in chunks]
                )
            except ValueError:
                self._tfidf_matrix = None
        else:
            self._tfidf_matrix = None

        self._dense_matrix: Optional[np.ndarray] = None
        if chunks and embed_fn is not None:
            try:
                vectors = _call_embed_fn(
                    embed_fn,
                    [f"{c.filename}\n{c.text}" for c in chunks],
                    input_type="passage",
                )
                if vectors and len(vectors) == len(chunks):
                    arr = np.asarray(vectors, dtype=np.float32)
                    norms = np.linalg.norm(arr, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    self._dense_matrix = arr / norms
            except Exception:
                self._dense_matrix = None

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        mode: Literal["hybrid", "bm25", "tfidf"] = "hybrid",
        embed_fn: Optional[Callable[..., Optional[list[list[float]]]]] = None,
    ) -> list[DocumentChunk]:
        if not self.chunks:
            return []

        n = len(self.chunks)
        k = min(top_k, n)

        bm25_scores = self._bm25.get_scores(_tokenize(query)) if self._bm25 is not None else np.zeros(n)
        bm25_ranks: dict[int, int] = {}
        if self._bm25 is not None:
            order = np.argsort(bm25_scores)[::-1]
            for rank, idx in enumerate(order):
                if bm25_scores[idx] > 0:
                    bm25_ranks[int(idx)] = rank

        tfidf_ranks: dict[int, int] = {}
        if self._tfidf_matrix is not None:
            q_vec = self._vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
            order = np.argsort(sims)[::-1]
            for rank, idx in enumerate(order):
                if sims[idx] > 0:
                    tfidf_ranks[int(idx)] = rank

        dense_ranks: dict[int, int] = {}
        active_embed_fn = embed_fn or self._embed_fn
        if mode == "hybrid" and self._dense_matrix is not None and active_embed_fn is not None:
            try:
                q_vecs = _call_embed_fn(active_embed_fn, [query], input_type="query")
                if q_vecs and len(q_vecs) == 1:
                    q_arr = np.asarray(q_vecs[0], dtype=np.float32)
                    q_norm = float(np.linalg.norm(q_arr))
                    if q_norm > 0 and q_arr.shape[0] == self._dense_matrix.shape[1]:
                        dense_sims = self._dense_matrix @ (q_arr / q_norm)
                        order = np.argsort(dense_sims)[::-1]
                        for rank, idx in enumerate(order):
                            dense_ranks[int(idx)] = rank
            except Exception:
                dense_ranks = {}

        if mode == "bm25":
            ranked = sorted(range(n), key=lambda i: bm25_ranks.get(i, n))
        elif mode == "tfidf":
            ranked = sorted(range(n), key=lambda i: tfidf_ranks.get(i, n))
        else:
            # Reciprocal Rank Fusion
            rrf_k = 60.0
            fused_scores = {
                i: (
                    (1.0 / (rrf_k + bm25_ranks.get(i, n)))
                    + (1.0 / (rrf_k + tfidf_ranks.get(i, n)))
                    + ((1.0 / (rrf_k + dense_ranks.get(i, n))) if dense_ranks else 0.0)
                )
                for i in range(n)
            }
            ranked = sorted(range(n), key=lambda i: fused_scores[i], reverse=True)

        selected = [self.chunks[i] for i in ranked[:k]]

        # Multi-document diversity: ensure missing files with lexical BM25 hits are represented
        # so high-density docs (e.g., short READMEs or small CSVs) don't crowd out large tables/PDFs.
        if k >= 3:
            all_files = {c.filename for c in self.chunks}
            selected_files = {c.filename for c in selected}
            missing_files = all_files - selected_files
            replacements_made = 0
            max_replacements = max(1, k // 2)

            if missing_files:
                candidate_indices: list[int] = []
                seen_missing: set[str] = set()
                for idx in ranked[k:]:
                    fname = self.chunks[idx].filename
                    if fname in missing_files and fname not in seen_missing and bm25_scores[idx] > 0:
                        candidate_indices.append(idx)
                        seen_missing.add(fname)

                for cand_idx in candidate_indices:
                    if replacements_made >= max_replacements:
                        break
                    file_counts: dict[str, int] = {}
                    for ch in selected:
                        file_counts[ch.filename] = file_counts.get(ch.filename, 0) + 1
                    for pos in range(k - 1, -1, -1):
                        if file_counts.get(selected[pos].filename, 0) >= 2:
                            selected[pos] = self.chunks[cand_idx]
                            replacements_made += 1
                            break

            if replacements_made == 0 and len(all_files) > 1 and len({c.filename for c in selected}) == 1:
                only_file = selected[0].filename
                for idx in ranked[k:]:
                    if self.chunks[idx].filename != only_file and bm25_scores[idx] > 0:
                        selected[-1] = self.chunks[idx]
                        break

        return selected
