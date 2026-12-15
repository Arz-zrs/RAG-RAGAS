# Local RAG demo

Start the LM Studio server at `http://127.0.0.1:1234` and load both a chat model
and an embedding model. The chat model cannot be used to generate embeddings.

Copy `.env.example` to `.env` if you do not already have one. Set `CHAT_MODEL`
and `EMBEDDING_MODEL` to the exact model IDs available in LM Studio, and set
`OPENAI_API_KEY` to your server token if authentication is enabled. Both clients
use these settings; an OpenAI cloud key is not required for the local server.

Install `requirements.txt` in your virtual environment, then run `main.py` from
the project root.

## Data Source (Mini Tugas Akhir)

The demo domain was switched from the previous tutor example to the **mini final
project** dataset: `data/stardew.txt`, a manual copy of **one single page** of
the Stardew Valley Wiki — the *Fish Guide*
(<https://stardewvalleywiki.com/Fish>). No crawling/scraping is performed; the
RAG system answers only from this one document. The wiki content is licensed
CC BY-NC-SA (attribution required).

## RAGAS Evaluation

`evaluation/` contains the evaluation harness:

- `evaluation/testset.jsonl` — 10 Q&A pairs (`question`, `ground_truth`)
  derived from the Fish Guide page.
- `evaluation/evaluate.py` — runs the real RAG pipeline for each question and
  scores it with RAGAS metrics: `faithfulness`, `answer_relevancy`
  (generation) and `context_precision`, `context_recall` (retrieval). Judge LLM
  and embeddings reuse the same LM Studio server.

Run from the project root (LM Studio server must be up):

```bash
pip install ragas datasets
python evaluation/evaluate.py
```
