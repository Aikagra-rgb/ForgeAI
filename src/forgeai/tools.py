"""Tool registry for generated ForgeAI agents (4 focused tools)."""

from __future__ import annotations

import ast
import csv
import datetime
import json
import math
import operator
import re
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

_SAFE_OPERATORS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "round": round,
    "min": min,
    "max": max,
    "abs": abs,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 20 or abs(left) > 1e6):
            raise ValueError("Exponent out of safe range.")
        return _SAFE_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id
        if fn_name in _SAFE_FUNCS:
            args = [_eval_ast(a) for a in node.args]
            return float(_SAFE_FUNCS[fn_name](*args))
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


def tool_calculator(expression: str, **_kwargs: Any) -> str:
    """Safely evaluate an arithmetic expression."""
    try:
        cleaned = expression.strip().replace("$", "")
        if len(cleaned) > 256:
            return "Calculator error: expression exceeds maximum length (256 characters)."
        cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
        cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d.(a-zA-Z_])", r"(\1/100)", cleaned)
        tree = ast.parse(cleaned, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 100:
            return "Calculator error: expression exceeds maximum complexity (100 AST nodes)."
        result = _eval_ast(tree)
        if result.is_integer():
            return str(int(result))
        return f"{result:.6g}"
    except Exception as exc:
        return f"Calculator error: {exc}"


def tool_current_date(**_kwargs: Any) -> str:
    """Return the current local and UTC date/time."""
    now_local = datetime.datetime.now().astimezone()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    return json.dumps(
        {
            "local_date": now_local.strftime("%Y-%m-%d"),
            "local_time": now_local.strftime("%H:%M:%S %Z"),
            "utc_iso": now_utc.isoformat(),
        }
    )


def detect_csv_delimiter(path: Path) -> str:
    """Detect the delimiter for CSV/TSV files (handling tab-separated .csv files cleanly)."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        sample = f.read(4096)
    first_line = next((line for line in sample.splitlines() if line.strip()), "")
    if "\t" in first_line and first_line.count("\t") >= first_line.count(","):
        return "\t"
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


_CSV_STOPWORDS = {
    "the", "and", "for", "with", "from", "what", "when", "where", "which",
    "who", "how", "are", "was", "were", "does", "did", "can", "could",
    "show", "find", "get", "list", "look", "lookup", "row", "rows", "csv",
    "tsv", "file", "data", "table", "value", "values", "about", "into",
    "that", "this",
}


def _parse_numeric_cell(raw: Any) -> float | None:
    """Parse a numeric value from a CSV cell, stripping currency symbols and commas."""
    text = str(raw or "").strip()
    if not text:
        return None
    cleaned = re.sub(r"[$€£¥,\s]", "", text)
    try:
        return float(cleaned)
    except ValueError:
        return None


def _score_csv_values(
    query: str,
    tokens: list[str],
    target_values: list[str],
    haystack: str,
) -> float | None:
    """Return a weighted relevance score for a row's values, or None if unmatched."""
    if not tokens:
        return 1.0
    if not any(tok in haystack for tok in tokens):
        return None

    score = 0.0
    clean_query = query.strip().lower()
    if clean_query and any(val == clean_query for val in target_values):
        score += 5.0

    for tok in tokens:
        if tok not in haystack:
            continue
        if any(val == tok for val in target_values):
            score += 2.0
        elif re.search(rf"\b{re.escape(tok)}\b", haystack):
            score += 1.5
        else:
            score += 1.0
        if len(tok) >= 5 or any(ch.isdigit() for ch in tok):
            score += 0.5

    if len(tokens) > 1 and all(tok in haystack for tok in tokens):
        score += 2.0
    return score


def tool_csv_lookup(
    query: str,
    filename: str = "",
    column: str = "",
    limit: int = 8,
    aggregate: str = "",
    docs_dir: str = "",
    **_kwargs: Any,
) -> str:
    """Search CSV/TSV files in docs_dir for matching rows or compute column aggregations."""
    if not docs_dir:
        return "CSV lookup error: docs_dir not configured."

    agg = (aggregate or "").strip().lower()
    valid_aggs = {"", "count", "sum", "min", "max", "avg"}
    if agg not in valid_aggs:
        return f"CSV lookup error: unsupported aggregate '{aggregate}'. Supported: count, sum, min, max, avg."
    if agg in {"sum", "min", "max", "avg"} and not column:
        return "CSV lookup error: 'column' is required for numeric aggregation (sum, min, max, avg)."

    base = Path(docs_dir)
    csv_files = sorted(
        p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".tsv"}
    )
    if filename:
        csv_files = [p for p in csv_files if p.name.lower() == Path(filename).name.lower()]

    if not csv_files:
        return f"No matching CSV/TSV files found in {docs_dir}."

    if query.strip() in {"", "*"}:
        tokens: list[str] = []
    else:
        raw_tokens = re.findall(r"[a-z0-9_.-]+", query.lower()) or [
            t.lower() for t in query.split() if t.strip()
        ]
        filtered = [t for t in raw_tokens if t not in _CSV_STOPWORDS]
        tokens = list(dict.fromkeys(filtered or raw_tokens))

    def _search(use_column: bool) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for csv_path in csv_files:
            delimiter = detect_csv_delimiter(csv_path)
            with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
                reader = csv.DictReader(f, delimiter=delimiter)
                if reader.fieldnames:
                    reader.fieldnames = [col.strip() if col else col for col in reader.fieldnames]
                for row_idx, row in enumerate(reader, start=1):
                    clean_row = {
                        (k.strip() if isinstance(k, str) else k): (v.strip() if isinstance(v, str) else v)
                        for k, v in row.items()
                        if k is not None
                    }
                    if use_column and column and column in clean_row:
                        target_values = [str(clean_row[column]).lower()]
                    else:
                        target_values = [str(v).lower() for v in clean_row.values()]
                    haystack = " ".join(target_values)
                    score = _score_csv_values(query, tokens, target_values, haystack)
                    if score is not None:
                        found.append(
                            {
                                "_score": score,
                                "_all_tokens": (not tokens) or all(tok in haystack for tok in tokens),
                                "file": csv_path.name,
                                "row": row_idx,
                                "data": clean_row,
                            }
                        )
        return found

    matches = _search(use_column=bool(column) and not agg)
    if column and not agg and not matches:
        matches = _search(use_column=False)

    if agg:
        all_tok_matches = [m for m in matches if m["_all_tokens"]]
        agg_rows = all_tok_matches if all_tok_matches else matches
        if agg == "count":
            if column:
                result_val: int | float | None = sum(
                    1 for m in agg_rows if str(m["data"].get(column, "")).strip()
                )
            else:
                result_val = len(agg_rows)
            return json.dumps(
                {
                    "aggregate": "count",
                    "column": column or None,
                    "matched_rows": len(agg_rows),
                    "numeric_values": 0,
                    "result": result_val,
                },
                ensure_ascii=False,
            )

        nums = [
            val
            for m in agg_rows
            if (val := _parse_numeric_cell(m["data"].get(column))) is not None
        ]
        if not nums:
            return json.dumps(
                {
                    "aggregate": agg,
                    "column": column,
                    "matched_rows": len(agg_rows),
                    "numeric_values": 0,
                    "result": None,
                },
                ensure_ascii=False,
            )
        if agg == "sum":
            raw_res = sum(nums)
        elif agg == "min":
            raw_res = min(nums)
        elif agg == "max":
            raw_res = max(nums)
        else:
            raw_res = sum(nums) / len(nums)
        clean_res: int | float = int(raw_res) if float(raw_res).is_integer() else round(raw_res, 6)
        return json.dumps(
            {
                "aggregate": agg,
                "column": column,
                "matched_rows": len(agg_rows),
                "numeric_values": len(nums),
                "result": clean_res,
            },
            ensure_ascii=False,
        )

    matches.sort(key=lambda m: m["_score"], reverse=True)
    top = [
        {k: v for k, v in m.items() if not k.startswith("_")}
        for m in matches[: max(1, min(limit, 20))]
    ]
    if not top:
        return f"No CSV rows matched query '{query}'."
    return json.dumps(top, ensure_ascii=False)


def _geocode_location(location_name: str) -> tuple[float, float, str]:
    """Resolve a city or place name to (latitude, longitude, display_name) via Open-Meteo Geocoding."""
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": location_name, "count": 1, "language": "en", "format": "json"}
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        payload = resp.json()
    results = payload.get("results") or []
    if not results:
        raise ValueError(f"Could not geocode location '{location_name}'.")
    hit = results[0]
    display = ", ".join(p for p in [hit.get("name"), hit.get("country")] if p) or location_name
    return float(hit["latitude"]), float(hit["longitude"]), display


def tool_open_meteo_weather(
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    location_name: str = "",
    **_kwargs: Any,
) -> str:
    """Fetch current weather and 3-day forecast from Open-Meteo (coordinates or city name)."""
    try:
        if latitude is None or longitude is None:
            if not location_name.strip():
                return "Open-Meteo error: provide either latitude and longitude, or a location_name."
            latitude, longitude, location_name = _geocode_location(location_name.strip())

        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,wind_speed_10m,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "forecast_days": 3,
            "timezone": "auto",
        }
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            payload = resp.json()
        return json.dumps(
            {
                "location": location_name or f"{latitude},{longitude}",
                "latitude": latitude,
                "longitude": longitude,
                "current": payload.get("current", {}),
                "daily": payload.get("daily", {}),
            }
        )
    except Exception as exc:
        return f"Open-Meteo API error: {exc}"


TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "csv_lookup": {
        "description": "Search structured CSV files in the knowledge folder by keyword or column.",
        "fn": tool_csv_lookup,
        "schema": {
            "type": "function",
            "function": {
                "name": "csv_lookup",
                "description": "Search CSV files in the document folder for rows matching a query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search keywords (e.g., part number, SKU, item name) or '*' for all rows."},
                        "filename": {"type": "string", "description": "Optional specific CSV/TSV filename."},
                        "column": {"type": "string", "description": "Optional column name to restrict search or aggregate over."},
                        "limit": {"type": "integer", "description": "Max rows to return (default 8)."},
                        "aggregate": {
                            "type": "string",
                            "enum": ["count", "sum", "min", "max", "avg"],
                            "description": "Optional aggregation over matching rows (requires 'column' for sum/min/max/avg).",
                        },
                    },
                    "required": ["query"],
                },
            },
        },
    },
    "calculator": {
        "description": "Evaluate exact arithmetic expressions (totals, percentages, unit conversions, lead times).",
        "fn": tool_calculator,
        "schema": {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Safely evaluate an arithmetic expression such as '(120 * 4) * 1.15'.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Arithmetic expression to compute."},
                    },
                    "required": ["expression"],
                },
            },
        },
    },
    "open_meteo_weather": {
        "description": "Fetch live weather and 3-day forecast for coordinates or a location_name via Open-Meteo.",
        "fn": tool_open_meteo_weather,
        "schema": {
            "type": "function",
            "function": {
                "name": "open_meteo_weather",
                "description": "Get current weather and 3-day forecast for coordinates (latitude/longitude) or a location_name.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "latitude": {"type": "number", "description": "Latitude in decimal degrees (optional if location_name is given)."},
                        "longitude": {"type": "number", "description": "Longitude in decimal degrees (optional if location_name is given)."},
                        "location_name": {"type": "string", "description": "City or place name (used to geocode when coordinates are omitted)."},
                    },
                    "required": [],
                },
            },
        },
    },
    "current_date": {
        "description": "Get the current local and UTC date and time.",
        "fn": tool_current_date,
        "schema": {
            "type": "function",
            "function": {
                "name": "current_date",
                "description": "Return the current local date, time, and UTC ISO timestamp.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    },
}


def format_tool_catalog() -> str:
    """Format the registered tool catalog with names, capabilities, and input requirements."""
    lines: list[str] = []
    for name, meta in TOOL_DEFINITIONS.items():
        params = meta["schema"]["function"]["parameters"].get("properties", {})
        required = set(meta["schema"]["function"]["parameters"].get("required", []))
        if params:
            param_desc = ", ".join(
                f"{p}{'*' if p in required else ''}: {spec.get('type', 'any')}"
                for p, spec in params.items()
            )
        else:
            param_desc = "none"
        lines.append(f"- `{name}`: {meta['description']} (inputs: {param_desc})")
    return "\n".join(lines)


def get_openai_tools(selected_names: list[str]) -> list[dict[str, Any]]:
    """Return OpenAI tool schemas for the selected tool names only."""
    return [TOOL_DEFINITIONS[name]["schema"] for name in selected_names if name in TOOL_DEFINITIONS]


def execute_tool(name: str, arguments: dict[str, Any], docs_dir: str = "") -> str:
    """Execute a registered tool safely and return a string result."""
    entry = TOOL_DEFINITIONS.get(name)
    if not entry:
        return f"Unknown tool: {name}"
    try:
        return str(entry["fn"](**arguments, docs_dir=docs_dir))
    except Exception as exc:
        return f"Tool '{name}' execution error: {exc}"
