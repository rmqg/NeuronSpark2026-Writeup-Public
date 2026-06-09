import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from rag_generate import REFUSAL_TEXT, answer_from_chunks, retrieval_query

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_OUT_PATH = PACKAGE_ROOT / "submission" / "results.json"


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_tfidf_index(corpus):
    docs = [item["title"] + "\n" + item["text"] for item in corpus]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    doc_matrix = vectorizer.fit_transform(docs)
    corpus_map = {item["chunk_id"]: item for item in corpus}
    return vectorizer, doc_matrix, corpus_map


def retrieve_tfidf_citations(question, corpus, corpus_map, vectorizer, doc_matrix, top_k=2):
    q_vec = vectorizer.transform([retrieval_query(question)])
    scores = (doc_matrix @ q_vec.T).toarray().ravel()
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top_indices = ranked[:top_k]
    chunks = []
    for idx in top_indices:
        chunk_id = corpus[idx]["chunk_id"]
        chunks.append(corpus_map[chunk_id])
    return chunks


def generate_submission(data_dir, out_path, top_k=2, limit=None):
    corpus = read_jsonl(data_dir / "corpus.jsonl")
    questions = read_jsonl(data_dir / "test_questions.jsonl")
    if limit is not None:
        questions = questions[:limit]

    vectorizer, doc_matrix, corpus_map = build_tfidf_index(corpus)
    result = []

    for item in questions:
        question = item["question"]
        chunks = retrieve_tfidf_citations(question, corpus, corpus_map, vectorizer, doc_matrix, top_k=top_k)
        answer = answer_from_chunks(question, chunks)
        if answer == REFUSAL_TEXT:
            result.append(
                {
                    "answer": answer,
                    "citations": [],
                    "id": item["id"],
                }
            )
        else:
            result.append(
                {
                    "answer": answer,
                    "citations": [chunk["chunk_id"] for chunk in chunks],
                    "id": item["id"],
                }
            )
        print(f"processed {item['id']}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("the output is saved to", out_path)
    print("question_number:", len(result))


def parse_args():
    parser = argparse.ArgumentParser(description="Generate NS-2026-02 RAG submission.")
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="directory containing corpus.jsonl and test_questions.jsonl",
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="optional smoke-test limit")
    return parser.parse_args()


def main():
    args = parse_args()
    generate_submission(Path(args.data_dir), Path(args.out), top_k=args.top_k, limit=args.limit)


if __name__ == "__main__":
    main()
