"""MCP server that searches the knowledge base with TF-IDF."""

import json
from functools import cache

from mcp.server.fastmcp import FastMCP
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from skillrouterbench.data.generate import documents

mcp = FastMCP("DocsServer", log_level="WARNING")


@cache
def _index():
    docs = documents()
    vectorizer = TfidfVectorizer(sublinear_tf=True)
    return docs, vectorizer, vectorizer.fit_transform([f"{d['title']} {d['text']}" for d in docs])


@mcp.tool()
def search_documents(query: str, top_k: int = 3) -> str:
    """Search the knowledge base. Returns the best matching documents with their doc_id."""
    docs, vectorizer, matrix = _index()
    scores = linear_kernel(vectorizer.transform([query]), matrix)[0]
    # Equal scores differ in the last digit between machines, so round and break ties by position.
    ranked = sorted(range(len(docs)), key=lambda i: (-round(scores[i], 9), -i))
    best = [i for i in ranked[:top_k] if scores[i] > 0]
    return json.dumps([{k: docs[i][k] for k in ("doc_id", "title", "text")} for i in best])


@mcp.tool()
def get_document(doc_id: str) -> str:
    """Return one document by its doc_id."""
    match = [d for d in _index()[0] if d["doc_id"] == doc_id]
    return json.dumps(match[0] if match else {"error": f"{doc_id} not found"})


if __name__ == "__main__":
    mcp.run()
