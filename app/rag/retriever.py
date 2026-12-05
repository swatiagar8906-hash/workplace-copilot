import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = "./db"


ROLE_LEVEL = {"employee": 1, "manager": 2, "hr": 3}


MAX_DISTANCE = None
NO_ANSWER = ("I couldn't find this in the policies available to your role. "
             "Please contact HR if you think you need this information.")

# Shown when the question has nothing to do with company policies at all.
# It must not mention roles or restricted content.
OFF_TOPIC = ("I can only answer questions about company policies, such as leave, "
             "work from home, travel or insurance etc.")

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
col = chromadb.PersistentClient(DB_PATH).get_collection("hr_policies")

# Cross-encoder reranker: reads the question and a chunk together and scores how well
# the chunk answers the question. Small (about 90 MB), runs locally, so chunk text never
# leaves the machine. Loaded the first time it is needed.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_reranker = None


def retrieve(query, role, k=5, max_distance=MAX_DISTANCE):
    
    level = ROLE_LEVEL[role]
    q_emb = model.encode([query]).tolist()

    res = col.query(
        query_embeddings=q_emb,
        n_results=k,
        where={"min_role_level": {"$lte": level}},   
    )

    
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if max_distance is not None and dist > max_distance:
            continue                      
        hits.append({"text": text, "meta": meta, "distance": dist})
    return hits           


def rerank(query, hits):
    """Return [(score, hit), ...] sorted by reranker score, best first."""
    global _reranker
    if not hits:
        return []
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL)
    scores = _reranker.predict([(query, h["text"]) for h in hits])
    return sorted(zip((float(s) for s in scores), hits), key=lambda p: -p[0])


def show(query, role, k=3):
    print("=" * 78)
    print(f"[{role.upper()}] {query}")
    hits = retrieve(query, role, k)
    if not hits:
        print("  -> NO ANSWER:", NO_ANSWER)
    for h in hits:
        m = h["meta"]
        print(f"  L{m['min_role_level']} | {m['doc_name']} > {m['section_heading']} "
              f"(p{m['page']}-{m['end_page']})  dist={h['distance']:.2f}")


if __name__ == "__main__":
    
    show("How many casual leaves do I get in a year?", "employee")
    show("How many casual leaves do I get in a year?", "manager")

    
    manager_questions = [
        "When can a manager reject a leave request?",
        "What checks should a manager do before approving a travel request?",
        "Who approves exceptions to the WFH policy?",
    ]
    for q in manager_questions:
        show(q, "employee")
        show(q, "manager")

    
    leaks = 0
    for q in manager_questions:
        for h in retrieve(q, "employee", k=20):
            if h["meta"]["min_role_level"] > ROLE_LEVEL["employee"]:
                leaks += 1
    print("=" * 78)
    print("ACCESS CHECK:", "FAILED, leaks =" if leaks else "PASSED, leaks =", leaks)
