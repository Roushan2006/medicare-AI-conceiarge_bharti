"""Seed SQLite and (re)build Chroma collections. Run: python -m scripts.ingest"""
import csv, json
from app.config import DATA_DIR
from app.db import init_db
from app.rag.store import get_client


# Chroma's local ONNX embedding model caps a single add() batch (5461 here),
# so large datasets must be written in smaller chunks.
BATCH = 1000


def _add_in_batches(collection, ids, documents, metadatas=None):
    for start in range(0, len(ids), BATCH):
        end = start + BATCH
        kwargs = {"ids": ids[start:end], "documents": documents[start:end]}
        if metadatas is not None:
            kwargs["metadatas"] = metadatas[start:end]
        collection.add(**kwargs)


def main():
    init_db(reset=True)
    client = get_client()
    for name in ("medical_kb", "catalog", "policies"):
        try:
            client.delete_collection(name)
        except Exception:
            pass

    faqs = json.loads((DATA_DIR / "medical_faqs.json").read_text())
    kb = client.create_collection("medical_kb")
    _add_in_batches(
        kb,
        ids=[f["id"] for f in faqs],
        documents=[f"{f['title']}. {f['text']}" for f in faqs],
        metadatas=[{"title": f["title"], "source": f["source"], "url": f["url"]} for f in faqs],
    )

    items = list(csv.DictReader(open(DATA_DIR / "products.csv")))
    cat = client.create_collection("catalog")
    _add_in_batches(
        cat,
        ids=[i["id"] for i in items],
        documents=[f"{i['name']}. {i['description']} Tags: {i['tags'].replace('|', ', ')}" for i in items],
    )

    pols = json.loads((DATA_DIR / "policies.json").read_text())
    pc = client.create_collection("policies")
    _add_in_batches(
        pc,
        ids=[p["id"] for p in pols],
        documents=[f"{p['title']}. {p['text']}" for p in pols],
        metadatas=[{"title": p["title"]} for p in pols],
    )
    print(f"Ingested {len(faqs)} medical docs, {len(items)} catalog items, {len(pols)} policies; SQLite seeded.")


if __name__ == "__main__":
    main()
