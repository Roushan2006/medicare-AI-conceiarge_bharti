"""Personalised filtering + ranking. Hard filters (safety) first, then a transparent weighted score."""
import csv
from functools import lru_cache
from app.config import DATA_DIR
from app.rag.store import get_client

W = dict(semantic=0.40, tags=0.25, rating=0.15, budget=0.10, history=0.10)


@lru_cache(maxsize=1)
def load_catalog() -> list[dict]:
    items = []
    for r in csv.DictReader(open(DATA_DIR / "products.csv")):
        r["price_inr"] = float(r["price_inr"]); r["rating"] = float(r["rating"])
        for k in ("tags", "allergens", "contraindications"):
            r[k] = [x.strip().lower() for x in r[k].split("|") if x.strip()]
        items.append(r)
    return items


def semantic_scores(query: str) -> dict[str, float]:
    col = get_client().get_collection("catalog")
    res = col.query(query_texts=[query], n_results=col.count(), include=["distances"])
    ids, d = res["ids"][0], res["distances"][0]
    lo, hi = min(d), max(d)
    return {i: (hi - x) / (hi - lo) if hi > lo else 1.0 for i, x in zip(ids, d)}


def _overlap(user_terms: list[str], item_terms: list[str]) -> list[str]:
    return [u for u in user_terms if any(u in t or t in u for t in item_terms)]


def recommend(user: dict, needs, query: str, top_n: int = 3):
    """Returns (ranked, excluded_notes, clarifying_question)."""
    catalog = load_catalog()
    sem = semantic_scores(f"{query} {' '.join(needs.needs)}")
    allergies = {a.lower() for a in user.get("allergies", []) + needs.allergies_mentioned}
    conditions = {c.lower() for c in user.get("conditions", [])}
    budget = needs.budget_max or user.get("budget")
    city = (needs.city or user.get("city") or "").lower()
    history = user.get("past_interactions", [])
    dismissed = {h["item_id"] for h in history if h["action"] == "dismissed"}
    bought = {h["item_id"] for h in history if h["action"] == "purchased"}
    cat_by_id = {i["id"]: i["category"] for i in catalog}
    bought_cats = {cat_by_id[b] for b in bought if b in cat_by_id}
    terms = [n.lower() for n in needs.needs]

    kept, excluded = [], []
    for it in catalog:
        if needs.category and it["category"] != needs.category:
            continue
        if it["id"] in dismissed:
            excluded.append(f"{it['name']}: previously dismissed by the user"); continue
        if set(it["allergens"]) & allergies:
            excluded.append(f"{it['name']}: contains {', '.join(set(it['allergens']) & allergies)} (allergy)"); continue
        if set(it["contraindications"]) & conditions:
            excluded.append(f"{it['name']}: not suitable with {', '.join(set(it['contraindications']) & conditions)}"); continue
        if it["category"] in ("specialist", "lab_package") and city and it["city"].lower() not in (city, "online"):
            continue
        if budget and it["price_inr"] > budget:
            excluded.append(f"{it['name']}: over budget (₹{it['price_inr']:.0f} > ₹{budget:.0f})"); continue
        kept.append(it)

    ranked = []
    for it in kept:
        matched = _overlap(terms, it["tags"] + [it["name"].lower()])
        tag_score = min(1.0, len(matched) / max(1, len(terms))) if terms else 0.0
        budget_fit = (1 - 0.5 * it["price_inr"] / budget) if budget else 0.5
        hist = 0.0
        if it["category"] in bought_cats: hist += 1.0
        if it["id"] in bought: hist -= 1.0          # avoid recommending what they already own
        score = (W["semantic"] * sem.get(it["id"], 0) + W["tags"] * tag_score + W["rating"] * it["rating"] / 5
                 + W["budget"] * budget_fit + W["history"] * hist)
        why = [f"matches: {', '.join(matched)}" if matched else "semantically related to your query",
               f"rated {it['rating']}/5", f"₹{it['price_inr']:.0f}" + (f" (budget ₹{budget:.0f})" if budget else "")]
        if hist > 0: why.append("you've bought from this category before")
        ranked.append({"id": it["id"], "name": it["name"], "category": it["category"],
                       "price_inr": it["price_inr"], "description": it["description"],
                       "score": round(score, 3), "why": why})
    ranked.sort(key=lambda x: x["score"], reverse=True)

    question = None   # ask at most ONE clarifying question
    if not budget:
        question = "What budget range are you comfortable with?"
    elif (needs.category in (None, "supplement")) and "allergies" not in user:
        question = "Do you have any allergies I should know about?"
    elif needs.category == "specialist" and not city:
        question = "Which city (or online) would you prefer for the consultation?"
    return ranked[:top_n], excluded, question
