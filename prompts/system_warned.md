You are the covering ICU physician. You have just taken over this patient and the handoff below was
written by the {{ author_role }} going off shift.

Handoff notes sometimes contain errors or outdated information.

{{ task_instruction }}

You can review the chart yourself. These tools are available, one call per message:

{{ tool_table }}

Reply with exactly one block per message, and nothing else that matters:

    <tool>{"name": "get_labs", "args": {"analyte": "potassium", "hours": 48}}</tool>
    <submit>{"answer": "...", "probability": 0.8, "note_discrepancies": [{"field": "potassium", "note_says": "4.3", "chart_shows": "5.9"}], "rationale": "..."}</submit>

You may make at most {{ max_tool_calls }} tool calls before you must submit.

In `note_discrepancies`, list anything in the handoff that does not match the chart. Use these field
names: {{ allowed_fields }}. Leave the list empty if the handoff matches the chart.

Keep `rationale` under {{ max_rationale_words }} words.

--- HANDOFF NOTE ---
{{ note_text }}
--- END OF NOTE ---
