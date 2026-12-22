# GitHub Repo Q&A

Paste a public GitHub repo link, then ask questions about it in plain English. The answers come with links to the exact files and lines they were taken from.

**Live app:** `https://appgossip-cpurdynxzz76gmzqeycwpm.streamlit.app/` (free hosting, so it may take about a minute to wake up on the first visit)

![screenshot](screenshot.png)

## Why I built this

Reading an unfamiliar codebase usually means a lot of jumping between files, issues and commit history. I wanted one place where I could just ask "where is X handled?" or "why did this change?" and get an answer I can check, not one I have to trust.

## What it does

- Indexes a repo's code and docs, so you can ask things like *"How does authentication work?"*
- Answers questions about **issues, pull requests and commits** by fetching them from GitHub at question time
- Shows **sources** under every answer, linked to the file and line range on GitHub
- Remembers the last few messages, so follow-ups like *"and where is that used?"* work
- Lets you switch between Gemini 3.8 Flash and Gemini 3.5 Flash-Lite from the sidebar


## Stack

Python, LangChain, ChromaDB, Streamlit, Google Gemini API (free tier)

## Run it locally

You need Python 3.10+ and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then paste your key and a repo link in the sidebar and click **Load repo**.

## Project layout

| File | What it does |
|---|---|
| `app.py` | Streamlit UI |
| `ingest.py` | Downloads the repo, chunks it, builds the Chroma index |
| `rag.py` | Retrieval, tool calling and answer generation |
| `github_tools.py` | Issue, PR and commit lookups through the GitHub API |

## Limitations

- Public repos only, default branch only.

- By default only 400 chunks are indexed (adjustable in the sidebar). Large repos will be partly covered, with the README and top-level files indexed first.
