import argparse
import json
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

DEFAULT_TITLE_WEIGHT = 2.0
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def tokenize_title_for_retrieval(title):
    tokens = jieba.lcut(title)
    if len(tokens) <= 1:
        return tokens
    return tokens[:-1]


def build_bm25_indexes(corpus):
    token_text = [jieba.lcut(item["text"]) for item in corpus]
    token_title = [tokenize_title_for_retrieval(item["title"]) for item in corpus]
    return BM25Okapi(token_text), BM25Okapi(token_title)


def retrieve_bm25(question, corpus, bm25_text, bm25_title, top_k=1, title_weight=DEFAULT_TITLE_WEIGHT):
    query_tokens = jieba.lcut(question)
    scores_text = bm25_text.get_scores(query_tokens)
    scores_title = bm25_title.get_scores(query_tokens)
    scores = []

    for i in range(len(corpus)):
        score = scores_text[i] + title_weight * scores_title[i]
        scores.append(score)

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return ranked_indices[:top_k], scores


def retrieve_citations(question, corpus, bm25_text, bm25_title, top_k=1, title_weight=DEFAULT_TITLE_WEIGHT):
    top_indices, _ = retrieve_bm25(
        question,
        corpus,
        bm25_text,
        bm25_title,
        top_k=top_k,
        title_weight=title_weight,
    )
    citations = []
    for idx in top_indices:
        citations.append(corpus[idx]["chunk_id"])
    return citations


def parse_args():
    parser = argparse.ArgumentParser(description="Smoke-test BM25 retrieval for NS-2026-02.")
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="directory containing corpus.jsonl",
    )
    parser.add_argument("--question", default="体育场地可以提前几天预约？")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--title-weight", type=float, default=DEFAULT_TITLE_WEIGHT)
    return parser.parse_args()


def main():
    args = parse_args()
    corpus = read_jsonl(Path(args.data_dir) / "corpus.jsonl")
    bm25_text, bm25_title = build_bm25_indexes(corpus)
    citations = retrieve_citations(
        args.question,
        corpus,
        bm25_text,
        bm25_title,
        top_k=args.top_k,
        title_weight=args.title_weight,
    )
    print(json.dumps({"question": args.question, "citations": citations}, ensure_ascii=False))


if __name__ == "__main__":
    main()
