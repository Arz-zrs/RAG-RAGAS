"""
Evaluasi RAG Mini Tugas Akhir dengan framework RAGAS.

Pipeline yang dievaluasi: data/stardew.txt (1 halaman Stardew Valley Wiki -
Fish Guide) -> chunking -> FAISS -> RAG chain (LM Studio, localhost:1234).

Metrik:
  - Retrieval : context_precision, context_recall
  - Generation: faithfulness, answer_relevancy

Jalankan:  python evaluate.py            (dari root repo)
Output  : evaluation/results/results.json + tabel skor di terminal.
"""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate as ragas_evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig
from ragas.embeddings import LangchainEmbeddingsWrapper

from app.config import CHAT_MODEL, EMBEDDING_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL
from app.document_loader import load_and_split_docs
from app.rag_chain import create_rag_chain
from app.vector_store import create_vector_store

ROOT = Path(__file__).resolve().parents[1]
TESTSET = ROOT / "evaluation" / "testset.json"
RESULTS = ROOT / "evaluation" / "results" / "results.json"


def build_samples():
    """Jalankan RAG pipeline asli untuk tiap pertanyaan di testset."""
    print("[1/3] Membangun vector store dari data/stardew.txt ...")
    chunks = load_and_split_docs(str(ROOT / "data" / "stardew.txt"))
    vector_db = create_vector_store(chunks)
    rag = create_rag_chain(vector_db)

    questions = json.loads(TESTSET.read_text(encoding="utf-8-sig"))
    print(f"[2/3] Menjalankan {len(questions)} query pada RAG chain ...")

    samples = []
    for i, item in enumerate(questions, 1):
        q = item["question"]
        docs = vector_db.similarity_search(q, k=3)
        answer = rag(q)
        print(f"  ({i}/{len(questions)}) {q[:60]}...")
        samples.append({
            "user_input": q,
            "retrieved_contexts": [d.page_content for d in docs],
            "response": answer,
            "reference": item["ground_truth"],
        })
    return samples


def main():
    samples = build_samples()

    # Judge LLM & embeddings memakai server LM Studio yang sama.
    judge_llm = LangchainLLMWrapper(
        ChatOpenAI(model=CHAT_MODEL, base_url=OPENAI_BASE_URL,
                   api_key=OPENAI_API_KEY, temperature=0)
    )
    judge_emb = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=EMBEDDING_MODEL, base_url=OPENAI_BASE_URL,
                         api_key=OPENAI_API_KEY, check_embedding_ctx_length=False)
    )

    dataset = Dataset.from_list(samples)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    for m in metrics:
        if hasattr(m, "llm"):
            try: m.llm = judge_llm
            except Exception: pass
        if hasattr(m, "embeddings"):
            try: m.embeddings = judge_emb
            except Exception: pass

    print("[3/3] Menjalankan evaluasi RAGAS (ini bisa beberapa menit) ...")
    result = ragas_evaluate(
        dataset=dataset, metrics=metrics,
        run_config=RunConfig(timeout=300, max_workers=2),
    )

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    df = result.to_pandas()
    df.to_csv(RESULTS.with_suffix(".csv"), index=False)
    metric_names = [m.name for m in metrics if m.name in df.columns]
    aggregate = {m: float(df[m].mean()) for m in metric_names}

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "base_url": OPENAI_BASE_URL,
            "chat_model": CHAT_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "dataset": "data/stardew.txt (Stardew Valley Wiki - Fish Guide, 1 halaman)",
            "num_samples": len(samples),
            "retrieval_k": 3,
            "chunk_size": 500,
            "chunk_overlap": 50,
        },
        "aggregate": aggregate,
        "per_sample": samples,
        "per_sample_scores": df[metric_names].to_dict(orient="records"),
    }
    RESULTS.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    # Tabel ringkasan (untuk screenshot)
    print("\n" + "=" * 52)
    print(" RAGAS EVALUATION REPORT - Mini Tugas Akhir (Stardew)")
    print("=" * 52)
    labels = {
        "faithfulness": "Faithfulness (generation)",
        "answer_relevancy": "Answer Relevancy (generation)",
        "context_precision": "Context Precision (retrieval)",
        "context_recall": "Context Recall (retrieval)",
    }
    for key, label in labels.items():
        score = payload["aggregate"].get(key)
        if score is None or score != score:  # None or NaN
            score = 0.0
        bar = "#" * int(score * 30)
        bar = "#" * int((score or 0) * 30)
        print(f" {label:<30} {score:.4f}  |{bar}")
    print("=" * 52)
    print(f" Hasil lengkap disimpan ke: {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()