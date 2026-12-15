# Paper summary: LLM-Driven Evaluation of Text Embedding Similarities for Job Posting Deduplication

Thivaios, Zervas, Tzimas (University of Peloponnese), Preprints.org, 13 June 2025, doi `10.20944/preprints202506.1143.v1`. **Not peer-reviewed.**
Local copy: [data/preprints202506.1143.v1.pdf](../data/preprints202506.1143.v1.pdf)

## Description

The paper detects duplicate job postings scraped from Greek job portals. It uses two stages: lightweight embeddings first find **candidate pairs**, then an **LLM judges** each pair as duplicate or distinct. The authors compare small open models with GPT-4 on that judging step.

## Process

1. **Preprocessing**: translate Greek to English with Phi-4, then strip HTML, fix encoding to UTF-8, remove URLs and special characters, lowercase.
2. **Blocking**: compare only postings at most 14 days apart.
3. **Embeddings**: WordLlama embeddings (16 MB, 256-d, runs on CPU). Each field (company, location, title, description) is embedded **separately**. For every pair of postings, the cosine similarity is computed field by field between the two elements of the pair. There is no label list: postings are compared with each other. Each field has its own threshold: company 0.9, location 0.9, title 0.8, description 0.7. The thresholds come from a sweep from 0.60 to 0.95 in steps of 0.05, scored by precision/recall on an expert-labelled set.
4. **Diff**: word-level diff (`difflib.SequenceMatcher`), with the differences highlighted in HTML, so the LLM looks only at what differs.
5. **LLM judge**: Mistral-7B-instruct, Llama-3.1-8B-instruct and GPT-4 (the figure says gpt-4o). Temperature 0.2, structured output via Pydantic + Instructor (`isDuplicate: bool` plus one diff note per field). Prompt rule: focus on meaning, not wording, but **any difference in role or location means distinct**.

## Evaluation

### Golden set: 214 pairs

- **Where the pairs come from**: about 6000 postings (14 days of scraping) go through stage 1, which outputs **214 candidate pairs**. These 214 pairs are the golden set.
- **Label**: humans mark each pair as *duplicate* or *distinct*.
- **Who labels**: 3 recruitment experts, each with 5+ years of experience.
- **How the labelling works**:
  1. *Training*: the experts practise on 50 examples whose labels are already known. Their agreement is measured with Fleiss' κ (1 = perfect agreement, 0 = no better than chance), which comes out at **κ = 0.82**, i.e. strong agreement. The paper does not say exactly which set the κ was computed on.
  2. *Labelling*: each of the 214 pairs is labelled independently by **2** experts.
  3. *Disagreements*: the 2 experts disagree on **10.3%** of the pairs, and a third expert decides those.
  4. *Quality check*: a random **10%** of the pairs is labelled again, and **98%** get the same label as the first time.

### Metrics

Each LLM answers yes/no on each of the 214 pairs. Each answer is compared with the golden label, which gives TP, FP, FN and TN, where *positive* = duplicate.

- Precision = TP / (TP + FP): of the pairs the LLM calls duplicates, how many really are.
- Recall = TP / (TP + FN): of the real duplicates, how many the LLM finds.
- Accuracy = (TP + TN) / 214.
- F1 = 2·P·R / (P + R).

### Results

| model      | Precision | Recall | Accuracy | F1   |
|------------|-----------|--------|----------|------|
| LLaMA-3-8B | 95.1      | 96.7   | 95.3     | 95.9 |
| Mistral-7B | 92.2      | 98.3   | 94.4     | 95.2 |
| GPT-4      | 98.3      | 96.7   | 97.2     | 97.5 |

### Statistical test

**McNemar's test** checks whether two models make significantly different errors on the same 214 pairs:
χ² = (|b − c| − 1)² / (b + c), df = 1. Here b counts pairs only model A gets wrong and c counts pairs only model B gets wrong.

| comparison         | p-value |
|--------------------|---------|
| GPT-4 vs LLaMA     | 0.424   |
| GPT-4 vs Mistral   | 0.424   |
| LLaMA vs Mistral   | 0.964   |

Every p-value is above 0.05, so no difference is significant, and the authors conclude that **small open models reach GPT-4 level** on this task.

### Our notes (not from the paper)

- The golden set contains only pairs that stage 1 already flagged. Recall therefore measures the LLM step only; duplicates the embeddings missed are never counted.
- With 214 pairs the test has little power, so "not significant" does not mean "equivalent".
