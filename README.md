# Assessment

This project contains the analysis of the job aseessment as described [here](./README.en.md).
It contains a notebook where we performed the first analysis, and a [main](main.py) python file for the cleaning and transformation procedure.

## Set up

To run the code, insert the `jobs.jsonl` in the `data/input` folder. Create a python virtual environment by, after installing uv, running in a terminal in the workspace folder
```bash
uv sync
```
which will create a .venv and install the dependencies according to the `pyproject.toml`

## Initial Analysis
We performed an initial analysis of the dataframe in [this notebook](analysis.ipynb).
We refer to the first markdown cell for an overview of the analysis, more precise observations and its results.

As said in such notebook, we want to address the problem of `de-facto duplicates`: items which have the same meaning but are different due to misspells, language or semantic: a classic NLP problem.

## Algorithmic NLP cleaning

We discuss procedure and results [here](./results/result_overview.md)