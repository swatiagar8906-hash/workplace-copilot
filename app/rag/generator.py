import os
import re

from dotenv import load_dotenv
from groq import Groq

from app.rag.retriever import retrieve, rerank, NO_ANSWER, OFF_TOPIC, ROLE_LEVEL

load_dotenv()                     


MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


RESTRICTED_CHECK = os.getenv("RESTRICTED_CHECK", "1") == "1"

# Restricted check with the reranker (measured with check_rerank.py, a local script).
# RERANK_CHECK=0 goes back to the older rule: refuse only if the closest chunk is restricted.
RERANK_CHECK = os.getenv("RERANK_CHECK", "1") == "1"
RERANK_POOL = 20      # chunks from the whole database that the reranker scores
RERANK_MARGIN = 1.4   # refuse if the best restricted chunk is less than this far behind
                      # the best allowed chunk (reranker score units)
RERANK_MIN_SCORE = 0.0  # ...and only if the reranker thinks that restricted chunk is relevant
                        # (MiniLM scores below 0 mean "does not answer the question")

# Experiment: choose the chunks given to the LLM with the reranker too.
# RERANK_CONTEXT=1: take the role's 20 closest chunks, rerank them, give the best k to the LLM.
# Off by default until the evaluation shows it helps.
RERANK_CONTEXT = os.getenv("RERANK_CONTEXT", "0") == "1"

# If even the closest chunk in the WHOLE database is farther than this,
# the question is not about company policies (measured with check_scope.py).
OFF_TOPIC_DISTANCE = 0.85

SYSTEM = """You are an HR policy assistant for NovaTech Solutions.
Answer the question using ONLY the numbered context passages in the user message.

Rules:
- If the passages do not directly answer the exact question, reply with exactly: NOT_FOUND
  Passages that are only about a related topic do not count as an answer.
- Do not use outside knowledge and do not guess.
- Do not change who or what a passage is about. For example, a list of what an employee must
  put in a request is not a list of what a manager must check.
- Write plain sentences or short bullet points. Do not use tables and do not use the | character.
- Be concise. Copy numbers, days and amounts exactly as written in the passages.
- On the last line write USED: followed by the passage numbers you used, for example: USED: 1, 3
"""


def build_context(hits):
   
    parts = []
    for i, h in enumerate(hits, start=1):
        parts.append(f"[{i}]\n{h['text']}")
    return "\n\n".join(parts)


def call_llm(system, user):
    
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY could not be found. Put it in the .env file in the project folder.")
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    extra = {}
    if MODEL.startswith("openai/gpt-oss"):
        extra["reasoning_effort"] = "low"     

    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.1,
        max_completion_tokens=2000,          
        **extra,
    )
    return (completion.choices[0].message.content or "").strip()


def build_citations(hits, used):
   
    groups = {}
    for n in used:
        if 1 <= n <= len(hits):
            m = hits[n - 1]["meta"]
            key = (m["doc_name"], m["section_heading"])
            g = groups.setdefault(key, [m["page"], m["end_page"]])
            g[0] = min(g[0], m["page"])
            g[1] = max(g[1], m["end_page"])

    citations = []
    for (doc, section), (p1, p2) in groups.items():
        pages = f"p.{p1}" if p1 == p2 else f"pp.{p1}-{p2}"
        citations.append(f"{doc}, {section}, {pages}")
    return citations


def top_hit_is_restricted(top, role):
    # top = closest chunk over the whole database (retrieved at hr level)
    return bool(top) and top[0]["meta"]["min_role_level"] > ROLE_LEVEL[role]


def restricted_by_rerank(question, role):
    """True if a chunk above the role's level fits the question about as well as
    (or better than) anything the role may see.

    The reranker scores chunks of every level, but only their levels and scores are
    used here; restricted text never goes to the LLM or to the user.
    """
    level = ROLE_LEVEL[role]
    if level == max(ROLE_LEVEL.values()):
        return False                      # nothing is above HR
    scored = rerank(question, retrieve(question, "hr", k=RERANK_POOL))
    allowed = [s for s, h in scored if h["meta"]["min_role_level"] <= level]
    restricted = [s for s, h in scored if h["meta"]["min_role_level"] > level]
    if not restricted or restricted[0] < RERANK_MIN_SCORE:
        return False                      # no relevant restricted chunk: let the LLM decide
    if not allowed:
        return True
    return allowed[0] - restricted[0] < RERANK_MARGIN


def context_hits(question, role, k=5):
    """The chunks given to the LLM. Always filtered by the role's level in ChromaDB."""
    if RERANK_CONTEXT:
        pool = retrieve(question, role, k=RERANK_POOL)      # still only chunks this role may see
        return [h for _, h in rerank(question, pool)[:k]]
    return retrieve(question, role, k)


def answer(question, role, k=5):
    # Closest chunk over the whole database. Used for two checks below.
    nearest = retrieve(question, "hr", k=1)

    # 1) Not about company policies at all: say so (same text for every role).
    if nearest and nearest[0]["distance"] > OFF_TOPIC_DISTANCE:
        return {"answer": OFF_TOPIC, "citations": []}

    hits = context_hits(question, role, k)
    if not hits:
        return {"answer": NO_ANSWER, "citations": []}

    if RESTRICTED_CHECK:
        if RERANK_CHECK:
            restricted = restricted_by_rerank(question, role)
        else:
            restricted = top_hit_is_restricted(nearest, role)
        if restricted:
            return {"answer": NO_ANSWER, "citations": []}

    user = f"Context passages:\n\n{build_context(hits)}\n\nQuestion: {question}"
    text = call_llm(SYSTEM, user)

    if not text or text.upper().startswith("NOT_FOUND"):
        return {"answer": NO_ANSWER, "citations": []}

    used = []
    m = re.search(r"^\s*USED:\s*(.*)$", text, re.I | re.M)
    if m:
        used = [int(n) for n in re.findall(r"\d+", m.group(1))]
        text = text[:m.start()].strip()

    return {"answer": text, "citations": build_citations(hits, used)}


def show(question, role):
    print("=" * 78)
    print(f"[{role.upper()}] {question}")
    r = answer(question, role)
    print(r["answer"])
    if r["citations"]:
        for c in r["citations"]:
            print("  Source:", c)
    elif r["answer"] not in (NO_ANSWER, OFF_TOPIC):
        print("  (no sources reported)")


if __name__ == "__main__":
    show("How many casual leaves do I get in a year?", "employee")
    show("When can a manager reject a leave request?", "employee")
    show("When can a manager reject a leave request?", "manager")
    show("What checks should a manager do before approving a travel request?", "employee")
    show("What checks should a manager do before approving a travel request?", "manager")
    show("What is the weather today?", "employee")
