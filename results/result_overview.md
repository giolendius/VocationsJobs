# NLP Cleaning

Many columns in the data contain the same thing written in different languages. The goal is to reduce this high variety to a single label from a list we define, in English. For example, `Germania`, `Deutschland` and `Germany` all become `Germany`. We started with the `nations` column, then we will extend the method to the other columns.

## The `nations` column

We found and read [this paper](https://www.preprints.org/manuscript/202506.1143) (Thivaios et al., 2025) which we [summarised here](../docs/paper_llm_dedup_summary.md). This, together with our previous experience in text deduplication, led us to:

1. **Use a cascade**: three steps. First a cheap and rough method with embeddings. Then a small LLM, only for the cases where the first step was not confident. Then a bigger LLM, only for the very hard cases. For `nations` we did not build the third step: it costs money, and the second step already solved 99.8% of the cases.
2. **Start with a small model**. The paper found that Llama-3.1-8B and Mistral-7B were not significantly worse than GPT-4 on this kind of task. So the small model goes first, and the big one is kept for the hard cases that remain.
3. **Measure everything against a hand-made golden set**. We built a **golden set** of ~1000 items and wrote the correct answer for each one, to test the results against.

## Procedure

Code: [src/nlp_cleaning.py](../src/nlp_cleaning.py).

1. **Normalise** each value: trim, lowercase, Unicode NFKC, and strip noise (such as "M/F/D" in job titles).
2. **Embedding**: LaBSE embeds the value and our 197 country labels. It is multilingual, so no translation step is needed. The nearest label wins. If the cosine similarity is above a threshold the answer is `sure`, otherwise `unsure`. We tried 0.80, 0.90 and 0.95. A higher threshold leaves more dubious cases to the LLM (higher cost) but gives fewer wrong associations.
3. **LLM round 1**: only the `unsure` values go to Llama-3.1-8B-Instruct. We call it through Cloudflare Workers AI, which has a free daily allowance and serves this model. One call per value, temperature 0.2. The prompt has the list of labels and asks for structured JSON: a label plus `sure`/`unsure`. An answer with a label not in the list counts as `unsure`.
4. **LLM round 2**: not implemented. A stronger model would take the last few cases still `unsure` after round 1 and give the final answer.
5. **Apply**: the final label is written into the column (e.g. `Germany`). Every stage keeps its own two columns (`<stage>_label`, `<stage>_confidence`) in the result table, filled only for the values that stage looked at.

## How we measure

Golden set: 997 job rows, 1257 items (one item = one nation in one row), covering all 129 distinct values. It is the 897 non-empty rows among the first 1000, plus 100 rows picked on purpose because they hold rare or hard values (Greek, Serbian and Arabic script, `Paesi Bassi`, `Corea Del Sud`, ...). Labels were written by hand, by one annotator with AI help. **Nobody checked them a second time**, so there is no agreement score like the paper's κ. `Europa` is not a country, its correct label is "none".

Per experiment we count: `sure` vs `unsure`, correct vs wrong overall, and correct vs wrong among the `sure` ones only. The second one matters most: a `sure` answer is the one nobody will look at again.

## Results

The output of each experiment is saved as a table in [data/output/](../data/output/). It is not tracked by git: regenerate it with `main.py`, with a Cloudflare token in a `.env` file.
The summary numbers are committed in [nations_experiments.csv](nations_experiments.csv).

Counts are on the 1257 items of the golden set. Percentages: `sure` and `correct` are out of 1257, `sure and correct` is out of the `sure` items. "Correct" counts the best guess even when it is `unsure`. The last evaluation step of the original plan (cost per stage) is not measured yet.

| embedding threshold | LLM round 1 | sure | unsure | correct | wrong | sure and correct | sure and wrong |
|---|---|---|---|---|---|---|---|
| 0.80 | X | 1238 (98.5%) | 19 | 1236 (98.3%) | 21 | 1226 (99.0%) | 12 |
| 0.90 | X | 1200 (95.5%) | 57 | 1236 (98.3%) | 21 | 1190 (99.2%) | 10 |
| 0.95 | X | 607 (48.3%) | 650 | 1236 (98.3%) | 21 | 607 (100.0%) | 0 |
| 0.95 | Llama-3.1-8B | 1255 (99.8%) | 2 | 1255 (99.8%) | 2 | 1254 (99.9%) | 1 |


If we count each of the 129 distinct values once, ignoring how often it appears, the results are:

| embedding threshold | LLM round 1 | distinct values right (of 129) |
|---|---|---|
| 0.80 | X | 119 (92.2%) |
| 0.90 | X | 119 (92.2%) |
| 0.95 | X | 119 (92.2%) |
| 0.95 | Llama-3.1-8B | 128 (99.2%) |

For the Llama run, three items are worth a look:
- `Slovensko`: the only real error. Llama answered Slovenia (right answer: Slovakia) and was `sure`. This is the "1" in `sure and wrong`.
- `Europa`: not a real error. The right answer is "none", Llama said "none", and the code counts two empty values as different. It is also one of the 2 `unsure` items.
- `Lettonia`: the other `unsure` item, but not wrong. Llama's best guess (Latvia) is right, it just was not `sure`.

## What the numbers say

**The threshold does not change what the embedding gets right, only how much it dares to say.** The overall score is the same in the three runs: 1236 of 1257. Raising the threshold just moves answers from `sure` to `unsure`. At 0.80 twelve items are `sure` and wrong. At 0.95 none are, but half of the items become `unsure`.

**The embedding's mistakes look like spelling, not meaning.** The cases with a high score and a wrong label: `Deutschland` → Denmark (0.91), `Slovensko` → Slovenia (0.93), `Türkiye` → Turkmenistan, `Alemania` → Armenia. LaBSE sees two words that look alike. That is why a high threshold cannot fix it: some wrong answers have a higher score than some right ones.

**98.3% is flattering.** `España` and `Italia` are 1000 of the 1257 items and the embedding gets them right. Counting each distinct value once, the embedding alone gets 119 of 129 right (92%).

**The LLM fixes most of the leftovers.** At 0.95, 59 distinct values (650 items) went to Llama, in about 16 seconds. It solved 57. `Deutschland` became Germany, `Ελλάδα` became Greece, `Paesi Bassi` became Netherlands. The result is 128 of 129 distinct values right.

**What is still wrong:**
- `Slovensko` → Slovenia, marked `sure` by Llama. This one is a real error, and because it is `sure` no later round would look at it.
- `Europa` is counted as wrong in the table, but it is not really: the right answer is "none", the model said "none", and the code compares two empty values as different. It is also `unsure`, because "none" is not in the label list.
- `Lettonia` is `unsure` but the best guess (Latvia) is right.
