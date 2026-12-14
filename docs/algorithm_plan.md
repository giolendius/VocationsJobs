# Plan: Embedding + LLM for value deduplication

Goal: assign each raw value of a column one label from a list we define, e.g. for `nations` the English country name (`Germania`, `Deutschland`, `Germany` → `Germany`). Start with `nations`, then extend to the other columns.

1. **Normalise**: clean data, trim, lowercase, Unicode NFKC, strip noise (such as "M/F/D").
2. **Embedding**: embed the raw values and our labels with a multilingual encoder (e.g. LaBSE, so there is no translation step). Each value gets its nearest label: `sure` if the similarity is above a threshold, `unsure` otherwise.
3. **Small LLM**: send only the `unsure` values, together with the label list. It returns a label plus `sure`/`unsure`, as structured output (Pydantic).
4. **Large LLM**: send only the values still `unsure`. It returns the final label.
5. **Apply**: write the label into the column (e.g. `Germany`).
6. **Evaluate**: compare with a golden set written by hand (value → correct label, `nations` first). Report accuracy per stage, the share of values each stage resolves, and the cost.
