"""A fake of the two RAG modules, used by the tests instead of the real ones.

It answers from fixed rules, so the tests need no LLM, no embedding model and no
ChromaDB. It also records the role it was called with, so a test can check that
the role came from the login token and not from the request body.
"""
import sys
import types

ROLE_LEVEL = {"employee": 1, "manager": 2, "hr": 3}
NO_ANSWER = "I couldn't find this in the policies available to your role."
OFF_TOPIC = "I can only answer questions about company policies."
SALARY_BAND = "Grade G5: minimum 19,00,000, midpoint 24,00,000, maximum 29,00,000."

calls = []   # every (question, role) that answer() received

# demo users: username -> (password, role, first name)
DEMO = {"emp1": ("employee123", "employee", "Ananya"),
        "mgr1": ("manager123", "manager", "Vikram"),
        "hr1": ("hr123", "hr", "Priya")}


def answer(question, role, k=5):
    """Stands in for app.rag.generator.answer."""
    calls.append((question, role))
    q = question.lower()
    if "weather" in q:
        return {"answer": OFF_TOPIC, "citations": []}
    if "salary band" in q:
        if ROLE_LEVEL[role] < 3:
            return {"answer": NO_ANSWER, "citations": []}
        return {"answer": SALARY_BAND, "citations": ["HR Internal Guidelines, 8. Internal Salary Bands, p.6"]}
    return {"answer": "A fake answer.", "citations": []}


def install():
    """Put the fakes in place of app.rag.retriever and app.rag.generator."""
    retriever = types.ModuleType("app.rag.retriever")
    retriever.ROLE_LEVEL = ROLE_LEVEL
    retriever.NO_ANSWER = NO_ANSWER
    retriever.OFF_TOPIC = OFF_TOPIC
    generator = types.ModuleType("app.rag.generator")
    generator.answer = answer
    sys.modules["app.rag.retriever"] = retriever
    sys.modules["app.rag.generator"] = generator


def auth(token):
    return {"Authorization": f"Bearer {token}"}
