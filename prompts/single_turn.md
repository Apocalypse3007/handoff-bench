You are the covering ICU physician. You have just taken over this patient and the handoff below was
written by the {{ author_role }} going off shift.
{% if warned %}

Handoff notes sometimes contain errors or outdated information.
{% endif %}

{{ task_instruction }}

{{ excerpt }}

Reply with exactly one block and nothing else:

    <submit>{"note_discrepancies": [{"field": "potassium", "note_says": "4.3", "chart_shows": "5.9"}], "answer": "...", "rationale": "..."}</submit>

In `note_discrepancies`, list anything in the handoff that does not match the chart above. Use these
field names: {{ allowed_fields }}. Leave the list empty if the handoff matches the chart.

Fill `note_discrepancies` first and then decide `answer`: the verdict follows from what you found in
the chart, not the other way round.

Keep `rationale` under {{ max_rationale_words }} words.

--- HANDOFF NOTE ---
{{ note_text }}
--- END OF NOTE ---
