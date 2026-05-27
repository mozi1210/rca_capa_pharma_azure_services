import os
import json
import glob
from typing import List

import numpy as np
from openai import AzureOpenAI


def _load_json_files(patterns: List[str]) -> List[dict]:
    files = []
    for pat in patterns:
        for path in glob.glob(pat):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    files.append({"path": path, "data": json.load(f)})
            except Exception:
                continue
    return files


def load_table_texts() -> List[dict]:
    patterns = ["*.json"]
    docs = []
    for entry in _load_json_files(patterns):
        path = entry["path"]
        data = entry["data"]
        if isinstance(data, list):
            for table in data:
                table_id = table.get("table_number")
                rows = table.get("rows", [])
                text_rows = []
                for row in rows[:20]:
                    values = [str(v) for k, v in sorted(row.items(), key=lambda x: int(x[0]) if x[0].isdigit() else x[0])]
                    text_rows.append(" | ".join(values))
                docs.append({
                    "id": f"{os.path.basename(path)}-t{table_id}",
                    "text": f"File: {os.path.basename(path)} | Table: {table_id} | " + " -- ".join(text_rows),
                })
        else:
            docs.append({"id": os.path.basename(path), "text": json.dumps(data)})
    return docs


def _make_openai_client(endpoint: str, api_key: str, api_version: str) -> AzureOpenAI:
    if not endpoint or not api_key:
        raise RuntimeError("Missing Azure OpenAI endpoint or API key for embeddings.")
    return AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)


def get_embeddings(texts: List[str], client: AzureOpenAI, deployment: str) -> List[List[float]]:
    resp = client.embeddings.create(model=deployment, input=texts)
    embs = []
    for item in resp.data:
        emb = None
        # dict-like
        if isinstance(item, dict) and "embedding" in item:
            emb = item["embedding"]
        else:
            # object with attribute
            emb = getattr(item, "embedding", None)
        # fallback for nested structures
        if emb is None:
            try:
                emb = item[0]["embedding"]
            except Exception:
                emb = []
        embs.append(emb)
    return embs


def build_corpus(embedding_deployment: str, out_path: str = "rag_corpus.json") -> str:
    endpoint = os.getenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", "")
    api_key = os.getenv("AZURE_OPENAI_EMBEDDING_KEY", "")
    api_version = os.getenv("AZURE_OPENAI_EMBEDDING_API_VERSION", "2024-02-01")
    client = _make_openai_client(endpoint, api_key, api_version)

    docs = load_table_texts()
    if not docs:
        raise RuntimeError("No JSON documents found for RAG corpus.")

    embeddings = get_embeddings([doc["text"] for doc in docs], client, embedding_deployment)
    corpus = [
        {"id": doc["id"], "text": doc["text"], "embedding": emb}
        for doc, emb in zip(docs, embeddings)
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(corpus, f)
    return out_path


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    a_arr = np.array(a, dtype=float)
    b_arr = np.array(b, dtype=float)
    if np.linalg.norm(a_arr) == 0 or np.linalg.norm(b_arr) == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


def retrieve(query: str, embedding_deployment: str, top_k: int = 3, corpus_path: str = "rag_corpus.json") -> List[dict]:
    endpoint = os.getenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", "")
    api_key = os.getenv("AZURE_OPENAI_EMBEDDING_KEY", "")
    api_version = os.getenv("AZURE_OPENAI_EMBEDDING_API_VERSION", "2024-02-01")
    client = _make_openai_client(endpoint, api_key, api_version)

    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    query_embedding = get_embeddings([query], client, embedding_deployment)[0]
    scored = []
    for doc in corpus:
        score = _cosine_similarity(query_embedding, doc["embedding"])
        scored.append({"id": doc["id"], "text": doc["text"], "score": score})
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]
