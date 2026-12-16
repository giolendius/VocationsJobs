# Assessment

This project contains the analysis of the job assessment as described [here](./README.en.md).
It contains a notebook where we performed the first analysis, and a [main](main.py) python file for the cleaning and transformation procedure.

## Structure of the repository

The code is contained in the folder **[src](src)**, with entrypoint [main](main.py).
Results of the analysis can be found in the files inside the [results folder](/results/)

### Running the code

To run the code, insert the `jobs.jsonl` in the `data/input` folder. 

Create a python virtual environment by, after installing uv, running in a terminal in the workspace folder
```bash
uv sync
```
which will create a .venv and install the dependencies according to the `pyproject.toml`

A cloudflare token (`CF_ACCOUNT_ID` and `CF_TOKEN`) is required to call the LLM and should be inserted in a `.env` file. Without it the code will run the embedding step, logs a warning and skips the LLM configurations.

## Initial Analysis
We performed an initial analysis of the dataframe in [this notebook](analysis.ipynb).
We refer to the first markdown cell for an overview of the analysis, more precise observations and its results.

As said in such notebook, we want to address the problem of `de-facto duplicates`: items which have the same meaning but are different due to misspells, language or semantic: a classic NLP problem.

## Algorithmic NLP cleaning

We discuss procedure and results [in this .md file](./results/cleaning_nations_overview.md).