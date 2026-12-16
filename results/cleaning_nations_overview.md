

Many columns in the data contain the same thing written in different languages. The goal is to reduce this high variety to a single label from a list we define, in English. For example, `Germania`, `Deutschland` and `Germany` all become `Germany`. We started with the `nations` column, then we will extend the method to the other columns.

# Cleaning the `nations` column

We found and read [this paper](https://www.preprints.org/manuscript/202506.1143) (Thivaios et al., 2025) which we [summarised here](../docs/paper_llm_dedup_summary.md). This, together with our previous experience in text deduplication, led us to:

1. **Use a cascade**: three steps. First a cheap and rough method with embeddings. Then a small LLM, only for the cases where the first step was not confident. Then a bigger LLM, only for the very hard cases. For `nations` we did not build the third step: it costs money, and the second step already solved 99.8% of the cases.
2. **Start with a small model**. The paper found that Llama-3.1-8B and Mistral-7B were not significantly worse than GPT-4 on this kind of task. So the small model goes first, and the big one is kept for the hard cases that remain.
3. **Measure everything against a hand-made golden set**. We built a **golden set**: for 997 job rows (corresponding to 1257 nations) we wrote the correct answer for each one, in order to measure the precision of our procedure and test the results against.

## Procedure

Code: [src/nlp_cleaning.py](../src/nlp_cleaning.py).

1. **Normalise** each value: trim, lowercase, Unicode NFKC, and strip noise (such as "M/F/D" in job titles).
2. **Embedding**: LaBSE embeds the value and our 197 country labels. It is multilingual, so no translation step is needed. The nearest label wins. If the cosine similarity is above a threshold the answer is `sure`, otherwise `unsure`. We tried 0.80, 0.90 and 0.95. A higher threshold leaves more dubious cases to the LLM (higher cost) but gives fewer wrong associations.
3. **LLM round 1**: only the `unsure` values go to Llama-3.1-8B-Instruct. We call it through Cloudflare Workers AI, which has a free daily allowance and serves this model. One call per value, temperature 0.2. The prompt has the list of labels and asks for structured JSON: a label plus `sure`/`unsure`. An answer with a label not in the list counts as `unsure`.
4. **LLM round 2**: not implemented. A stronger model would take the last few cases still `unsure` after round 1 and give the final answer.
5. **Apply to golden set**: the results are written in dataframes and saved to csv. Every stage keeps its own two columns (`<stage>_label`, `<stage>_confidence`) in the result table, filled only for the values that stage looked at.

## How we measure

Given our golden set, for each experiment we counted:
- `correct` vs `wrong`: the number of correctly/wrongly identified items w.r.t. the golden set.
- `sure` vs `unsure`: the number of items the experiment was confident or not; i.e. the number of items which would go to the next stage for more detailed labelling or instead "confirmed".
- `correct` vs `wrong` among the `sure` ones only. The latter matters most: a `sure` answer is the one nobody will look at again (the "false confidence"). We believe minimizing those is the most important goal of the procedure.

## Results

The output of each experiment is saved as a table in [data/output/](../data/output/). Those are exceptionally committed to git for the sake of the evaluation of this assessment only: this would of course not be done in a regular procedure.
The summary numbers are committed in [nations_experiments.csv](nations_experiments.csv).

Counts are on the 1257 items of the golden set. Percentages: `sure` and `correct` are out of 1257, `sure and correct` is out of the `sure` items. "Correct" counts the best guess even when it is `unsure`. The last evaluation step of the original plan (cost per stage) is not measured yet.

| embedding threshold | LLM round 1 | sure | unsure | correct | wrong | sure and correct | sure and wrong |
|---|---|---|---|---|---|---|---|
| 0.80 | X | 1238 (98.5%) | 19 | 1236 (98.3%) | 21 | 1226 (99.0%) | 12 |
| 0.90 | X | 1200 (95.5%) | 57 | 1236 (98.3%) | 21 | 1190 (99.2%) | 10 |
| 0.95 | X | 607 (48.3%) | 650 | 1236 (98.3%) | 21 | 607 (100.0%) | 0 |
| 0.95 | Llama-3.1-8B | 1255 (99.8%) | 2 | 1255 (99.8%) | 2 | 1254 (99.9%) | 1 |

#### Distinct values
Above, numbers are inflated my a small set of highly present values like `España` and `Italia`. It might be more interesting to look at the 129 distinct values only, ignoring how often they appear:

| embedding threshold | LLM round 1 | correct (of 129) | correct and sure (of 129) |
|---|---|---|---|
| 0.80 | X | 119 (92.2%) | 110 (85.3%) |
| 0.90 | X | 119 (92.2%) | 93 (72.1%) |
| 0.95 | X | 119 (92.2%) | 70 (54.3%) |
| 0.95 | Llama-3.1-8B | 128 (99.2%) | 126 (97.7%) |

For the Llama run, three items are worth a look:
- `Slovensko`: the only error. Llama answered Slovenia (right answer: Slovakia) and was `sure`. This is the "1" in `sure and wrong`.
- `Europa`: not a real error. The right answer is "none", Llama said "none", and the code counts two empty values as different. It is also one of the 2 `unsure` items.
- `Lettonia`: the other `unsure` item, but not wrong. Llama's best guess (Latvia) is right, it just was not `sure`.

### Observations

**A higher threshold means higher certainty** The overall score stays the same in the three runs, but we pass more and more items to LLM, with possible higher costs. However, we give the needed attention to edge cases.

**Embedding results**. 98.3% is a good results, but overstates the quality: `España` and `Italia` are 1000 of the 1257 items and the embedding gets them right. Counting each distinct value once, the embedding alone gets 119 of 129 right (92%).

**The LLM gets it almost completely right.** With embedding with 0.95 threshold, 59 distinct values (650 items) went to Llama, which solved 57 correctly. `Deutschland` became Germany, `Ελλάδα` became Greece, `Paesi Bassi` became Netherlands. \
The result is 128 of 129 distinct values right. The only errors being
- `Slovensko` → Slovenia, an error marked `sure` by Llama. This is problematic since no later round would look at it.
- On `Europa` the model was `unsure`, and the model guessed "none" correctly.
- On `Lettonia` is `unsure` but the best guess (Latvia) would have been right.

## Solution scaling: integration, quality monitoring

## Integration with new data

As we designed the solution for this column, integration with new data is straightforward. This cleaning procedure works on one value at a time against a fixed list, so new values do not constitute a problem. It would be different if we had a deduplication problem (like the pairs approach from the paper).

To design the pipeline, the cleaning step would go after ingestion and before search and analytics. The key piece is a **lookup table**, where we would store raw and cleaned values.

| raw value | label | pipeline version |
|---|---|---|
| `Deutschland` | Germany | v1.0 |
| `España` | Spain | v1.0 |
| `Slovensko` | Slovenia | v1.0 |
| `Lettonia` | Latvia | v1.0 |

With the table, only new values never encountered before would go through the complete pipeline embedding --> LLM1 --> LLM2. The LLMs are called only for the rare new values, saving precious tokens.

### Monitoring, errors and feedback

To monitor errors for new values, we could implement the `sure` and `unsure` even for the last stage, so that final `unsure` values would be read by a human and after revision saved to the lookup table and added to the golden set, so the next version is tested on it.

Additionally, we could substitute the boolean with a `confidence metric` to better understand the LLM certainty.

### Changes, updates and rollback

The code, label list, thresholds, prompt and model name all live in the git repo and are thus subject to version control. Every release gets a git tag (`v1.0`, `v1.1`, ...) and that tag is the "pipeline version" stored in the lookup table.

To change anything (new label, new threshold, new LLM), we would test on the golden set and evaluate; then, test on the lookup tables and check for any differences.

Updates were handled with tags, and rollbacks are simple: we go back to the previous tag and re-run only the rows labelled by the bad version. 

Nothing is ever lost, because the raw data is never touched.

# The `taxonomy_name` column

Contrary to the "nations" column, many other features do not have a `natural` target: while the world nations are defined (almost) objectively, this is not the case for a taxonomy or skill names: there is no target and no correct answer. 
For example, taxonomy presents items in broad areas (`sales`, `production`, `others`), while other are very specific jobs (`beeBreeder`, `avionicsInspector`). 

We considered a few options on how to approach it:
1. **Cosine similarity with a target list.** Same procedure as with nations: we define a target list of accepted taxonomy labels. Each value goes to its nearest label, then the LLM rounds handle the unsure ones.
2. **Pairs, as in the paper.** Embed the values, compare them two by two with cosine similarity, ask an LLM "same family or not?". Similar to the deduplication procedure of the paper, this comes with the downsides that we would miss the "big picture": we have no pairs of possible duplicates, only a list of values.
3. **Cluster first.** Cluster the embeddings, then let an LLM name and/or merge the clusters. The taxonomy would come from the data, but the names can change at every run. To evaluate it we would have to score the groups and not the labels. 

Furthermore, approaches 2 and 3 present a new problem with integration of new data. Deduplication or clusterization for new data would need to run on the sum of old and new data, so, supposing we already processed $n$ records and a new batch of size $m$ requires a new cleaning, it would require: 
```math
\text{Cleaning with Target}\to O(m)\\
\text{Deduplication/Clusterization}\to O(n\ m)
```