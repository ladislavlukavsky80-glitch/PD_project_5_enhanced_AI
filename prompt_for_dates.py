# prompt_for_dates.py
def system_prompt():
    return (
        "You are a strict OCR for a single date field. "
        "Return data only by calling the provided function with valid JSON. "
        "Never return prose."
    )

def instructions_single():
    return (
        "You will see ONE vertical grid cut from a scanned page (a single strip). "
        "Your ONLY task: read the DATE written *below* the grid and normalize it to YYYY-MM-DD. "
        "If you cannot read it, return an empty string. "
        "Do not infer from context, do not guess."
    )

def tool_schema_emit_date():
    return [{
        "type": "function",
        "function": {
            "name": "emit_date",
            "description": "Emit only the date for this strip.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "pattern": "^(|\\d{4}-\\d{2}-\\d{2})$"}
                },
                "required": ["date"],
                "additionalProperties": False
            }
        }
    }]
