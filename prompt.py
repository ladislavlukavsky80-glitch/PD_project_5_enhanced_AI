# prompt.py
def system_prompt():
    return (
        "You are a strict OCR + table extractor. "
        "Return data only by calling the provided function with valid JSON. "
        "Never return prose."
    )

def instructions_single():
    return (
        "You will see ONE vertical grid (a narrow table) cut from a scanned page.\n"
        "It has 20 labeled rows for hours (5..24, ascending or descending)\n"
        "and 4 state columns to the right of the time column.\n\n"
        "Tasks:\n"
        "  1) Read the hour labels to keep the row order consistent.\n"
        "  2) For each row decide four state cells: \"\", \"X\", \"S\", or \"?\".\n"
        "     • \"X\" = two crossing diagonal strokes inside the cell band.\n"
        "     • \"S\" = a handwritten letter S (sleeping).\n"
        "     • \"\"   = empty cell (only grid lines present).\n"
        "     • \"?\"  = unclear/low-confidence; prefer \"?\" over guessing.\n"
        "  3) Read the date below the grid and normalize to YYYY-MM-DD or \"\".\n\n"
        "Use the TWO provided images:\n"
        "  - Image A = original.\n"
        "  - Image C = GUIDE overlay for THIS strip: vertical lines are exact cell borders;\n"
        "    horizontal bands (20) mark row regions; hour numbers sit at row centers.\n"
        "When deciding a cell (row r, column c), restrict evidence STRICTLY to the rectangle\n"
        "between the two horizontal guide lines of row r and between the two vertical guide\n"
        "lines of the state column c in Image C. The left time column is NOT a state column.\n"
        "Ignore all straight horizontal or vertical lines — they are grid borders, not marks.\n"
        "Only diagonal ink strokes forming an 'X' (cross) count as a mark.\n"
        "Do not mark cells that contain only straight lines or parts of the printed grid.\n"
        "If unsure, use \"?\". Return ONLY via the function tool."
        "Empty means no ink inside the cell band (ignore grid lines and touching noise). "
        "Marks must be two diagonal strokes that cross near the cell center; single slanted line is not enough."
        "Use the guide (Image C) and restrict evidence strictly to the exact cell rectangle; do not infer an entire column."
    )

def tool_schema_emit_table():
    return [{
        "type": "function",
        "function": {
            "name": "emit_table",
            "description": "Emit parsed single grid (one strip).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "pattern": "^(|\\d{4}-\\d{2}-\\d{2})$"},
                    "rows": {
                        "type": "array", "minItems": 20, "maxItems": 20,
                        "items": {
                            "type": "object",
                            "properties": {
                                "hour": {"type": "integer", "minimum": 5, "maximum": 24},
                                "c1": {"type": "string", "enum": ["", "X", "S", "?"]},
                                "c2": {"type": "string", "enum": ["", "X", "S", "?"]},
                                "c3": {"type": "string", "enum": ["", "X", "S", "?"]},
                                "c4": {"type": "string", "enum": ["", "X", "S", "?"]}
                            },
                            "required": ["hour","c1","c2","c3","c4"],
                            "additionalProperties": False
                        }
                    },
                    "col_sums": {
                        "type": "object",
                        "properties": {
                            "c1": {"type": "integer", "minimum": 0, "maximum": 20},
                            "c2": {"type": "integer", "minimum": 0, "maximum": 20},
                            "c3": {"type": "integer", "minimum": 0, "maximum": 20},
                            "c4": {"type": "integer", "minimum": 0, "maximum": 20}
                        },
                        "additionalProperties": False
                    }
                },
                "required": ["rows", "date"],
                "additionalProperties": False
            }
        }
    }]
