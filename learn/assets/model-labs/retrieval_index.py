import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile


def fixture():
    return {
        "schema_version": 1,
        "documents": [
            {"id": "registration", "revision": 1, "group": "members",
             "text": "Registration deadline is Friday.\n\nBring your confirmation email."},
            {"id": "registration", "revision": 2, "group": "members",
             "text": "Registration deadline is Wednesday.\n\nBring your confirmation email."},
            {"id": "budget", "revision": 1, "group": "staff",
             "text": "Registration deadline budget. Registration deadline planning is confidential."},
            {"id": "venue", "revision": 1, "group": "members",
             "text": "The meeting room opens at nine."},
        ],
        "current": {"registration": 2, "budget": 1, "venue": 1},
        "queries": [
            {"id": "deadline", "text": "registration deadline", "groups": ["members"],
             "expected": ["registration:2:0"]},
            {"id": "staff", "text": "confidential", "groups": ["staff"],
             "expected": ["budget:1:0"]},
            {"id": "denied", "text": "confidential", "groups": ["members"], "expected": []},
            {"id": "unknown", "text": "parking", "groups": ["members"], "expected": []},
        ],
        "top_k": 2,
    }


def validate_documents(documents):
    if not isinstance(documents, list) or not documents or len(documents) > 1000:
        raise ValueError("Use 1..1000 documents in this local lab")
    seen = set()
    for document in documents:
        for field in ("id", "group", "text"):
            if not isinstance(document.get(field), str) or not document[field].strip():
                raise ValueError("Document id, group and text must be nonempty strings")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", document["id"]):
            raise ValueError("Document IDs use letters, digits, underscores or hyphens")
        if type(document.get("revision")) is not int or document["revision"] < 1:
            raise ValueError("Document revision must be a positive integer")
        identity = (document["id"], document["revision"])
        if identity in seen:
            raise ValueError("Duplicate document revision")
        seen.add(identity)


def build_index(documents, path):
    validate_documents(documents)
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.execute("CREATE TABLE chunks (chunk_id TEXT UNIQUE, doc_id TEXT, revision INTEGER, access_group TEXT, body TEXT)")
            connection.execute("CREATE VIRTUAL TABLE search USING fts5(body)")
            for document in documents:
                paragraphs = [part.strip() for part in document["text"].split("\n\n") if part.strip()]
                for position, body in enumerate(paragraphs):
                    chunk_id = f'{document["id"]}:{document["revision"]}:{position}'
                    cursor = connection.execute(
                        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                        (chunk_id, document["id"], document["revision"], document["group"], body))
                    connection.execute("INSERT INTO search(rowid, body) VALUES (?, ?)", (cursor.lastrowid, body))
    finally:
        connection.close()


def retrieve(path, query, groups, current, limit=2):
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("top_k must be an integer from 1 to 100")
    if not isinstance(query, str) or not isinstance(groups, list) or any(
            not isinstance(group, str) or not group for group in groups):
        raise ValueError("Query and access groups have invalid types")
    if not isinstance(current, dict) or any(
            not isinstance(key, str) or type(value) is not int or value < 1
            for key, value in current.items()):
        raise ValueError("Current revisions must map document IDs to positive integers")
    terms = re.findall(r"\w+", query, flags=re.UNICODE)
    if len(terms) > 50 or len(current) > 1000 or len(groups) > 100:
        raise ValueError("Query exceeds this lab's limits")
    if not terms or not groups or not current:
        return []
    expression = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
    access_slots = ",".join("?" for group in groups)
    revision_clauses = " OR ".join("(chunks.doc_id=? AND chunks.revision=?)" for key in current)
    parameters = [expression, *groups]
    for document_id, revision in current.items():
        parameters.extend((document_id, revision))
    parameters.append(limit)
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        records = connection.execute(
            "SELECT chunks.chunk_id, chunks.doc_id, chunks.revision, chunks.body, bm25(search) AS score "
            "FROM search JOIN chunks ON chunks.rowid=search.rowid "
            f"WHERE search MATCH ? AND chunks.access_group IN ({access_slots}) "
            f"AND ({revision_clauses}) ORDER BY score, chunks.chunk_id LIMIT ?", parameters).fetchall()
        return [dict(record) for record in records]
    finally:
        connection.close()


def run(config):
    documents = config["documents"]
    validate_documents(documents)
    queries = config["queries"]
    if not isinstance(queries, list) or not queries:
        raise ValueError("Need evaluation queries")
    identifiers = [query["id"] for query in queries]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate query IDs")
    if any(not isinstance(query["expected"], list) or
           any(not isinstance(item, str) for item in query["expected"]) for query in queries):
        raise ValueError("Expected evidence must be a list of chunk IDs")
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "index.sqlite"
        build_index(documents, path)
        results = []
        for query in queries:
            hits = retrieve(path, query["text"], query["groups"], config["current"], config["top_k"])
            retrieved = {hit["chunk_id"] for hit in hits}
            expected = set(query["expected"])
            passed = bool(retrieved & expected) if expected else not retrieved
            results.append({"id": query["id"], "hits": hits, "passed": passed,
                            "hit_at_k": bool(retrieved & expected) if expected else None,
                            "expected": query["expected"]})
        indexed = path.read_bytes()
    positive = [row for row in results if row["expected"]]
    negative = [row for row in results if not row["expected"]]
    fingerprint = hashlib.sha256(json.dumps(documents, sort_keys=True).encode()).hexdigest()
    available = {(document["id"], document["revision"]) for document in documents}
    missing = sorted(document_id for document_id, revision in config["current"].items()
                     if (document_id, revision) not in available)
    return {
        "scope": "Real SQLite FTS5 retrieval over synthetic English paragraphs; no embeddings or LLM.",
        "sqlite_version": sqlite3.sqlite_version, "corpus_sha256": fingerprint,
        "positive_hit_at_k": sum(row["passed"] for row in positive) / len(positive) if positive else None,
        "negative_empty_rate": sum(row["passed"] for row in negative) / len(negative) if negative else None,
        "passed_queries": sum(row["passed"] for row in results), "queries": len(results),
        "missing_current_revisions": missing,
        "all_checks_passed": not missing and all(row["passed"] for row in results),
    }, {"index.sqlite": indexed, "queries.jsonl": results}
