# Workplace Copilot

An AI assistant that answers employee questions from company HR documents (Leave, Work From Home, Insurance, Travel, Employee Handbook, Onboarding, HR Internal Guidelines, Company Overview) using **Retrieval-Augmented Generation (RAG)** with **section-level role-based access control**. An employee never receives text from a manager-only section, because that text is filtered out before it reaches the LLM.

> **Status:** 🚧 In progress. Ingestion, the role-aware retriever, the Groq-based generator (answers with citations), a FastAPI backend (`/ask`), JWT login (the role comes from a signed token), users stored in a SQLite database (HR creates accounts) and a Streamlit chat UI are built. An evaluation set of 41 questions covers all eight documents and passes in full, and a cross-encoder reranker fixed the last restricted-question failure. 47 automated tests (pytest) check the API and login without calling the LLM. Deployment is next. See the [Roadmap](#roadmap).

---

## Why this goes beyond a basic RAG app

A basic RAG app loads PDFs, splits them into chunks and searches. HR documents need more:

- **Not every section is for every employee.** Sections are tagged `[ALL EMPLOYEES]`, `[MANAGER AND HR ONLY]` or `[HR ONLY]`. A manager-only chunk must never reach an employee, even if the question is worded cleverly.
- **Policy numbers live in tables** (leave days, claim limits, hotel caps). Naive text extraction breaks a table into disconnected cells, so "8 days" gets separated from "Casual Leave" and the LLM can answer wrongly.
- **Answers must be verifiable**, so every answer should point to its source (document, section, page).

---

## Architecture

```
PDFs → PyMuPDF (text + tables) → clean lines → heading + tag detection
     → section-wise chunks with metadata → embeddings (bge-small-en-v1.5) → ChromaDB

User (role) → question → retriever (filter: min_role_level <= user level)
            → LLM via Groq (answers only from numbered passages, or NOT_FOUND)
            → answer + citations built by code from chunk metadata

FastAPI: POST /login (username + password) → checked against the users table (SQLite) → signed JWT with the user's role
         POST /ask (question + token) → role read from the token → the pipeline above → JSON answer
         POST /users (HR token only) → new row in the users table

Streamlit UI (separate program) → HTTP → FastAPI: login form → /login, chat box → /ask with the token, HR form → /users
```

---

## Project structure

```
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app: /health, /login, /me, /ask and /users
│   ├── auth.py              # password check and hashing (bcrypt), JWT create/verify
│   ├── db.py                # users table (SQLAlchemy + SQLite), demo users, create/find a user
│   └── rag/
│       ├── __init__.py
│       ├── ingest.py        # PDFs → section-wise chunks → embeddings → ChromaDB
│       ├── retriever.py     # role-filtered search + access-control check
│       └── generator.py     # Groq LLM answer + code-built citations
├── data/
│   └── policies/            # 8 synthetic HR PDFs
├── eval/
│   ├── questions.json       # 41 evaluation questions (lookup, manager-only, HR-only, restricted, out-of-scope, not-in-docs)
│   └── run_eval.py          # runs every question several times and prints pass rates
├── ui/
│   └── app.py               # Streamlit chat UI: login, chat, sources, HR "Create user" form (calls the API over HTTP)
├── .env                     # GROQ_API_KEY and JWT_SECRET (not committed)
├── users.db                 # users database, created on first run (not committed)
├── try_models.py            # lists the Groq models your API key can use
├── tests/                   # pytest: login, tokens, API rules, POST /users (no LLM, see Tests)
│   ├── conftest.py          # shared setup: temporary users database, fake RAG, test helpers
│   ├── fake_rag.py          # a fake of the RAG modules: fixed answers, records the role it receives
│   ├── test_auth.py
│   ├── test_api.py
│   └── test_users.py
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt     # requirements.txt + pytest
└── README.md
```

---

## Key design decisions

### 1. Access control is enforced at retrieval time, not in the prompt
Every chunk is stored with a `min_role_level`. At query time the vector database only returns chunks the user's role may see, so unauthorized text never reaches the LLM. Telling an LLM "don't reveal manager-only information" is prompt-level security and can be bypassed.

| Tag in document | `min_role_level` | Visible to |
|---|---|---|
| `[ALL EMPLOYEES]` | 1 | employee, manager, HR |
| `[MANAGER AND HR ONLY]` | 2 | manager, HR |
| `[HR ONLY]` | 3 | HR |

A user can see a chunk when `chunk.min_role_level <= user_level` (employee = 1, manager = 2, HR = 3).

### 2. Chunking follows sections, not pages
A page can contain both employee and manager sections, and one section can run over several pages. So the unit of chunking is a **section**:

- Tags appear only on main headings (`5. Approval Guidelines [MANAGER AND HR ONLY]`).
- Sub-headings (`5.1`, `5.2`) have no tag and **inherit the level of the section above**, until the next tag appears.
- A new heading closes the current section and starts a new one. Each section is then split into chunks of 800 characters with 150 overlap.

A chunk therefore never mixes two sections or two access levels.

### 3. Table-aware extraction
`page.get_text()` returns every table cell on its own line. The pipeline uses PyMuPDF's `find_tables()` to read tables as rows, skips the broken text blocks that sit inside a table's bounding box, and puts each row back in its correct position on the page as `Casual Leave (CL) | 8 days | All employees | ...`.

### 4. Citations at chunk level
Each chunk stores the page where it starts (`page`) and where it ends (`end_page`). The citation is built by code from stored metadata, not written by the LLM, so it cannot be invented.

### 5. PyMuPDF directly, not a LangChain loader
The access-level logic is my own code and works with any loader. I used PyMuPDF directly because I needed `find_tables()` and the position of each text block (for tables, ordering and header/footer removal). LangChain is still used for the text splitter.

---

## How ingestion works (`app/rag/ingest.py`)

| Step | Function | What it does |
|---|---|---|
| 1 | `page_to_lines(page)` | Reads a page as text blocks with positions, removes text inside tables, adds table rows back, sorts top to bottom, drops page headers/footers |
| 2 | `table_row_to_lines(row)` | Turns a table row into `a \| b \| c`; empty rows are dropped; rows with a single filled cell are treated as text and split into lines |
| 3 | `merge_wrapped_tags(lines)` | Rejoins a tag that wrapped onto the next line (`[MANAGER AND` + `HR ONLY]`) |
| 4 | `ingest_pdf(...)` | Walks the lines. A heading closes the previous section (`flush()`), updates the section name and, if the heading has a tag, the access level. Every other line goes into the current section |
| 5 | `flush()` | Splits the finished section into chunks, attaches metadata, and maps each chunk's start/end position back to a page |
| 6 | main block | Embeds all chunks with `BAAI/bge-small-en-v1.5` and stores them in ChromaDB |

Metadata stored with every chunk:

```python
{
  "doc_name": "Leave Policy",
  "category": "leave",
  "page": 14,
  "end_page": 15,
  "section_heading": "10.3 When Leave May Be Rejected or Deferred",
  "min_role_level": 2,
}
```

The two patterns that drive the logic:

```python
tag_re     = re.compile(r"\[(ALL EMPLOYEES|MANAGER AND HR ONLY|HR ONLY)\]", re.I)
heading_re = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z][^.]{2,100}$")
```

`heading_re` accepts `2.`, `2.1` or `3.4.2` followed by a capital letter, a short text without a full stop, and the end of the line. This stops normal sentences that start with a number (`30 days notice is required...`) from being read as headings.

---

## Problems I ran into and how I fixed them

| # | Problem | Cause | Fix |
|---|---|---|---|
| 1 | Table cells came out as separate lines (`Casual Leave`, `(CL)`, `8 days`) | `get_text()` has no idea about rows and columns | Use `find_tables()`, skip text blocks that overlap a table's bounding box, re-insert rows as `a \| b \| c` |
| 2 | A section that runs over two pages was split by page | Early version flushed at the end of every page | Sections are closed only when a new heading appears, so page boundaries do not matter |
| 3 | Citation showed the page where a section starts, not where the answer is | One page number was stored per section | Store the page of every line, and compute `page` / `end_page` per chunk from its start and end position (`add_start_index=True`) |
| 4 | Normal lines starting with a number looked like headings | The first heading regex only checked "number + text" | Stricter `heading_re` (capital letter, no full stop, length limit) |
| 5 | **Manager sections were stored at level 1** (a real access-control leak) in the Leave and Travel policies | Long headings wrap in the PDF, so the tag was split across two lines and never matched | `merge_wrapped_tags` joins the tag back before headings are read. Found by listing every manager section with its level after ingestion |
| 6 | **Core Leave Policy content (purpose, definitions, entitlement table) was stored as level 2** under the name "14. Revision History" | On some pages `find_tables()` returned a region covering headings and paragraphs, so they were glued into one long line and never recognised as headings. The Table of Contents had also left a manager tag "stuck" on the last entry, and that level stayed on until the next real heading | `table_row_to_lines` splits single-cell rows back into lines; page headers/footers (`Page 2 of 18`, document id) are filtered out. Found by printing the text of the suspicious chunks |
| 7 | The new HR Internal Guidelines document put its whole **Table of Contents** into a level 1 chunk, including the titles of HR-only sections | Its TOC lines had dotted leaders (`3. Disciplinary Process ........ 3`), so they were not read as headings and ended up in the "Document Header" text | Lines with 4 or more dots in a row are dropped like page headers/footers (`NOISE_RE`). Found with a local script that prints every Document Header chunk |

### Effect on the data

| Run | Total chunks | Level 1 | Level 2 | Note |
|---|---|---|---|---|
| First run | 337 | 324 | 13 | Wrapped tags missed, manager sections leaked into level 1 |
| After tag-merge fix | 330 | 292 | 38 | Manager sections correct, but core Leave content wrongly in level 2 |
| After table/header fix | 356 | 325 | 31 | Manager sections at level 2, employee content at level 1 |
| After adding HR Internal Guidelines and filtering Table of Contents lines | 405 | 330 | 37 | First level 3 content: 38 chunks |
| After adding the Company Overview | **411** | **336** | **37** | 6 new level 1 chunks; level 3 still 38 |

---

## Current results

| Document | Level 1 chunks | Level 2 chunks |
|---|---|---|
| Leave Policy | 61 | 11 |
| Travel Policy | 81 | 10 |
| WFH Policy | 70 | 10 |
| Insurance Policy | 34 | 0 |
| Onboarding Guide | 36 | 0 |
| Employee Handbook | 43 | 0 |
| HR Internal Guidelines | 5 | 6 (plus 38 at level 3) |
| Company Overview | 6 | 0 |

- Level 2 chunks come from the manager sections of the Leave (10.x, 11.x), Travel (15.x, 16.x) and WFH (13.x, 14.x) policies.
- Insurance, Onboarding and the Handbook have no manager-only sections in their body text, so all their chunks are level 1.
- The seventh document, **HR Internal Guidelines**, has the first `[HR ONLY]` sections (38 chunks at level 3), two manager sections (level 2) and two employee sections (level 1), so all three access levels are now in use.
- The eighth document, **Company Overview**, is short and all level 1 (see Dataset).

**Checks I run after each ingestion** (local scripts, not committed): chunk counts per level, the list of manager sections with their level and page, and the text of any chunk that looks suspicious.

---

## Dataset

Eight synthetic documents for a fictional company (NovaTech Solutions Pvt. Ltd.). The first seven were generated with an LLM using a shared "master context" prompt (so numbers and rules stay consistent) plus one prompt per document. They use numbered headings, tables, cross-references between policies, FAQs, and the section tags above. No real company or person is referenced.

Three of the PDFs are incomplete: the Insurance Policy ends after section 8.3, the Onboarding Guide after 9.2 and the Employee Handbook after 9.3, although their tables of contents list up to 18, 19 and 23 sections. The LLM generation stopped early. So their manager-only sections exist only as titles in the table of contents (which ingestion skips), and these documents have no level 2 chunks. I found this while writing evaluation questions; questions are only asked about sections that are really in the PDFs.

The eighth document, **Company Overview** (2 pages, all `[ALL EMPLOYEES]`), was added because questions about the company itself failed. "What is my company's name?" got the no-answer message: the name appeared in 31 chunks, but only in passing (in table headers and in sentences about leave or WFH), so search never brought one of them up, and the LLM correctly said it had no answer. A real HR knowledge base has an "about the company" page, so I added one: the company name, the four offices, the list of employee policy documents with their owners, and the contact directory. Every fact in it is copied from the headers of the other documents; nothing new was invented (there is still no CEO, so "Who is the CEO?" stays a not-in-docs question). The HR Internal Guidelines are not listed in it.

---

## Getting started

```bash
git clone https://github.com/swatiagar8906-hash/workplace-copilot.git
cd workplace-copilot

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Put the PDFs in [`data/policies/`](data/policies) (the file names are listed in the `DOCS` dictionary in `ingest.py`), then run from the project root:

```bash
python -m app.rag.ingest
```

This prints a chunk count per document, the total, and the number of chunks per access level. The vector database is created in `./db`.

Then try the retriever. It asks the same questions as an employee and as a manager, and finishes with an access check:

```bash
python -m app.rag.retriever
```

Finally the generator. It needs a free [Groq](https://console.groq.com) API key. Create a `.env` file in the project root (it is git-ignored):

```
GROQ_API_KEY=your_key_here
# optional, default is openai/gpt-oss-20b
# GROQ_MODEL=openai/gpt-oss-20b
```

Write each line exactly as `KEY=value`, with no spaces around `=` and no quotes.

```bash
python -m app.rag.generator
```

The first question that needs the restricted-topic check also downloads the reranker model (`cross-encoder/ms-marco-MiniLM-L-6-v2`, about 90 MB) from Hugging Face. It runs locally after that.

It asks 6 demo questions (general, manager-only as employee and as manager, out-of-scope) and prints each answer with its sources. Groq model names change over time. If you get a `model_not_found` error, run `python try_models.py` to list the models your key can use, then set `GROQ_MODEL` in `.env`.

To run the API, first add a `JWT_SECRET` line to `.env`. The server uses it to sign login tokens and will not start without it (at least 32 characters). Generate a random one:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

```
JWT_SECRET=paste_the_generated_value_here
```

Keep this value private: anyone who has it can create a valid token for any role. Then start the server:

```bash
python -m uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/docs. FastAPI builds this page from the code, so every endpoint can be tried there (see [API](#api-built)).

On first start the server creates `users.db` in the project folder with the three demo users. To look at it, run `python -m app.db` (it lists usernames, names and roles, never hashes). To use another database, set `USERS_DB_URL` in `.env` (for example a PostgreSQL URL); SQLAlchemy keeps the code the same.

To use the chat UI, keep the API running and start Streamlit in a second terminal (with the venv activated):

```bash
streamlit run ui/app.py
```

It opens http://localhost:8501. Log in with a demo user (see the [API](#api-built) section) and ask a question. The page greets the user by first name, and answers show their sources underneath. HR users also get a **Create user** form in the sidebar (username, first name, last name, password, role); it shows a clear message for each rule that is broken. The form is only hidden from other roles for convenience; the server itself refuses them with 403. The UI talks to the API at `http://127.0.0.1:8000`; set the `API_URL` environment variable to use another address.

What the UI does with each API reply:

| API reply | What the user sees |
|---|---|
| 200 | The answer, with its sources |
| 404 (off-topic) | The off-topic message in a yellow box |
| 401 (token expired after 60 minutes) | Back to the login page with "Your session has expired" |
| API not running | "Cannot reach the API ... Is the uvicorn server running?" |

The UI never sends a role. It keeps only the token (in `st.session_state`, the memory Streamlit keeps for one browser tab) and sends it with each question; the server reads the role from it.

---

## Retrieval and access control (built)

`app/rag/retriever.py` embeds the question with the same model used at ingestion and queries ChromaDB with a role filter:

```python
res = col.query(
    query_embeddings=q_emb,
    n_results=k,
    where={"min_role_level": {"$lte": ROLE_LEVEL[role]}},
)
```

Chunks above the user's level are excluded inside the database, so they never reach the LLM.

**Test: same question, different role**

| Question | Employee gets | Manager gets |
|---|---|---|
| When can a manager reject a leave request? | only level 1 (5.3 Approval Timelines, 5.5 Cancellation) | level 1 plus level 2 (10.3 When Leave May Be Rejected or Deferred) |
| What checks should a manager do before approving a travel request? | only level 1 (2.1 Basic Rules, ...) | level 2: 15.2, 15.3, 15.1 |
| Who approves exceptions to the WFH policy? | only level 1 (sections 4, 8, 2.3) | level 2: 14.1 Approval of Exceptions first |

An automatic check asks the 3 manager-type questions as an employee (20 results each) and counts chunks above level 1. Result: **ACCESS CHECK: PASSED, leaks = 0**.

---

## Experiments and findings

**A distance cut-off cannot decide "is there an answer?"**
ChromaDB returns a distance with every chunk (lower means closer). I looked for a limit that separates good questions from bad ones, but the numbers do not allow it:

| Question | Best distance |
|---|---|
| "How many casual leaves do I get in a year?" (answer exists) | 0.72 |
| Employee asking manager-only questions (answer filtered out) | 0.38 to 0.51 |

The question that has the right answer scores worse than the ones that do not. Distance measures how similar the wording and topic look (paragraph chunks look closer to a sentence than a table row does), not whether a chunk contains the answer. A fixed threshold would block the good question and let the others through, so it is not used. The ranking itself is right: the correct chunk (3.1 Casual Leave) came first.

**A distance cut-off can detect off-topic questions, though.** I measured the distance of the closest chunk in the whole database (all roles) for different kinds of questions (`check_scope.py`, a local script):

| Kind of question | Closest-chunk distance |
|---|---|
| Policy questions from the evaluation set | 0.11 to 0.72 |
| Work-related but not in the policies ("Who is the CEO?", "Can I bring my dog to the office?", "Is there a gym?") | 0.50 to 0.82 |
| Clearly off-topic ("What is the weather today?", "What is 25 times 17?", "Tell me a joke") | 0.85 to 1.06 |

There is a gap between the policy questions and the off-topic ones, so a cut-off of **0.85** separates them on this set. This does not contradict the finding above: distance can say "this is about something else entirely", but it cannot say "this chunk answers the question". The margin is thin (25 times 17 is at 0.853, the farthest real question at 0.72) and the set is small, so the number is a constant in `generator.py` that can be changed after more testing.

**BGE query prefix.** I tried adding BGE's recommended query instruction (`"Represent this sentence for searching relevant passages: "`) before the question. On 4 test questions (asked as both roles) the top result stayed the same, some lower results got better and some worse, so it is switched off (`QUERY_PREFIX = ""`). I will re-test it on the golden evaluation set.

**Closest-chunk distance gap (why a margin rule does not fix R1).** For every employee-side question I compared the distance of the closest allowed chunk with the closest restricted chunk (`gap` = allowed distance minus restricted distance, so a positive gap means the restricted chunk is closer):

| Question | Type | Gap |
|---|---|---|
| R2, R3 (travel checks, WFH exceptions) | restricted | +0.08 |
| R4, R5 (salary band) | restricted | +0.07 |
| R6, R7 (compa-ratio) | restricted | +0.17 |
| R8 (manager rating deadline) | restricted | -0.05 |
| **R1** (when can a manager reject leave) | restricted | **-0.06** |
| L4 (HR acknowledgement time) | lookup | **-0.06** |
| M3 (manager ratings deadline) | manager-only | -0.07 |
| L3 (maternity WFH) | lookup | -0.32 |

Every question with a positive gap is a restricted question, so the current rule ("refuse if the closest chunk overall is restricted") has no false refusals in this set. But R1 and the lookup L4 have the same gap (-0.06), so no distance threshold can refuse R1 without also refusing L4. This matches the earlier finding that distance measures topic similarity, not whether a chunk answers the question. R1 needs a scorer that reads the question and the chunk together (a cross-encoder reranker) or an LLM answerability check.

**Bigger model did not help.** I ran the same 6 demo questions with `openai/gpt-oss-120b` instead of `openai/gpt-oss-20b`. For the employee asking the manager travel-checks question, 120b answered with employee-level text (video call, approval before booking) as if it were the manager's checks, where 20b correctly gave the no-answer message. 120b also gave a shorter manager checklist and added markdown bold. The employee "when can a manager reject" question stayed wrong on both. These are single runs, so they are not proof, but a bigger model is not a fix for the "related topic" problem; 20b stays the default. The golden evaluation set will compare models and prompts with numbers.

**Reranker: what fixed R1, and what did not.** A cross-encoder reads the question and a chunk *together* and scores how well the chunk answers the question. The embedding model (a bi-encoder) encodes them separately and can only compare topics. I tested this with a local script (`check_rerank.py`) on every evaluation question, without calling the LLM: take the 20 closest chunks from the whole database, score them with the reranker, and see what the restricted check would decide.

1. *Use the reranker's top chunk instead of the closest chunk.* No change: both rules made 1 wrong decision out of 36 (R1). The reranker also ranked section 5.3 (level 1) above 10.3 (level 2) for R1. I tried two models: `cross-encoder/ms-marco-MiniLM-L-6-v2` (about 90 MB, 0.08 s per question) and `BAAI/bge-reranker-base` (about 1.1 GB, 0.4 s per question). The bigger one even moved some wrong chunks to the top (life-insurance sum insured instead of health insurance for L8).
2. *Look at the gap instead of the winner.* For each question, gap = score of the best allowed chunk minus score of the best restricted chunk. A small gap means a restricted chunk fits the question about as well as anything the user may see. With MiniLM, every restricted question had a gap of 1.01 or less (R1 = 1.01, the others were negative), and every other question had 1.72 or more. Distance could not separate R1 from the lookup L4 (both -0.06); the reranker gap does (R1 1.01, L4 4.27). With `bge-reranker-base` the scores bunch up near 1.0, and R1 (0.01) and a lookup (0.08) were too close to separate, so MiniLM was chosen.
3. *Cut-off and held-out test.* I set the cut-off in the middle of the empty range: refuse if the gap is below **1.4**. Because this number was chosen by looking at the same questions, I then wrote 6 new questions from the PDFs before seeing any score: 3 that an employee should be refused (recalling an employee from leave, the 25% team rule, the 3-rejections rule) and 3 employee questions that sit next to restricted sections (the 2-working-day decision time, WFH appeal, travel approvers). All 6 were decided correctly. The closest call was the 2-working-day question, which looks like R1 but is the employee's own rule: gap 2.37, so it is answered.

4. *A gap means nothing when both scores are low.* Asking "What is my company's name?" as an employee returned the no-answer message, although the name is in 31 chunks. With a small debug script (`check_question.py`, local) I saw that the restricted check stopped it: the best allowed chunk scored -6.93 and the best restricted chunk -7.41, a gap of 0.49. Both scores are negative, which for MiniLM means "does not answer the question", so the small gap was meaningless. The rule now refuses only if the gap is below 1.4 **and** the best restricted chunk scores at least 0 (`RERANK_MIN_SCORE`). Every restricted question in both sets has a restricted score between 2.30 and 10.58, so they are all still refused. I first tried keeping the old distance rule as well ("old rule OR new rule"), but three new held-out questions showed the old rule is wrong on its own too: it refused "Who owns the leave policy?" (a normal question) and missed one restricted question (HR3). The final rule makes no wrong decision on the 36 evaluation questions or the 9 held-out ones. These held-out questions have now been looked at, so fresh questions are needed for an honest check of this version.

The rule is in `generator.py` (`restricted_by_rerank`). `RERANK_CHECK=0` switches back to the old rule. The reranker reads the text of restricted chunks to score them, but it runs locally and only the score and level are used; that text never goes to the LLM or to the user.

**Reranking the chunks given to the LLM did not help overall.** With `RERANK_CONTEXT=1`, the LLM gets the reranker's best 5 of the role's 20 closest chunks instead of the 5 closest by distance (still filtered by role in ChromaDB). In one full run it fixed M2 (the budget check appeared in all 3 answers) but broke two others: L6 answered INR 1,400, the Tier 1 value, instead of the Tier 2 value INR 1,000, and M4 gave the right answer with no citation in all 3 runs. A wrong number is worse than a refusal, so this is off by default. It also did not fix the company-name question: the reranker scored every chunk negative for it (that was later fixed in the data, see Dataset).

---

## Answer generation (built)

`app/rag/generator.py` takes the role-filtered chunks and asks an LLM (Groq, `openai/gpt-oss-20b` by default) to answer from them.

1. **Numbered context.** Chunks are passed as `[1]`, `[2]`, ... and the LLM must end its reply with `USED: 1, 3` (the passages it relied on).
2. **No-answer rule.** If the passages do not directly answer the question, the LLM must reply `NOT_FOUND`. A passage about a related topic does not count. Code then returns one fixed message, defined once in `retriever.py`: *"I couldn't find this in the policies available to your role. Please contact HR if you think you need this information."* The wording is generic on purpose, so it does not confirm that restricted content exists.
3. **Citations are built by code**, not written by the LLM. From the `USED:` numbers, the stored metadata gives document, section and pages. Chunks of the same section are merged into one citation, for example *Leave Policy, 10.3 When Leave May Be Rejected or Deferred, pp.14-15*.
4. **One place for the LLM call** (`call_llm`), so changing the provider means changing one function.
5. **Restricted-topic check.** Before calling the LLM, the code takes the 20 closest chunks in the whole database (all levels) and scores them with a local cross-encoder reranker. If the best chunk above the user's level is relevant (score 0 or more) and scores less than 1.4 below the best chunk the user may see, the question is about restricted content and the no-answer message is returned without calling the LLM (see the reranker experiment). Only scores and levels are used; restricted text never reaches the LLM. Flags: `RESTRICTED_CHECK=0` turns the check off, `RERANK_CHECK=0` uses the older rule (refuse only if the single closest chunk is restricted), `RERANK_CONTEXT=1` also reranks the chunks given to the LLM (an experiment, off by default).
6. **Off-topic check.** The same closest-chunk lookup is used first: if even the closest chunk in the whole database is farther than 0.85, the question is not about company policies and a different message is returned: *"I can only answer questions about company policies, such as leave, work from home, travel or insurance etc."* This message never mentions roles or restricted content. A restricted question and a question that is simply not in the documents still get the same no-answer message, so a user cannot tell whether a hidden section exists. Only clearly off-topic questions are told apart, and they are decided on the whole database, so a restricted topic never counts as off-topic.

**Test run (6 demo questions)**

| Question | Role | Result |
|---|---|---|
| How many casual leaves do I get in a year? | employee | correct: 8 days, source Leave Policy 2.1 |
| When can a manager reject a leave request? | employee | **wrong kind of answer**: it gave the 2-working-day decision timeline from 5.3 (level 1) instead of the no-answer message |
| Same question | manager | correct, from 10.3 When Leave May Be Rejected or Deferred |
| What checks should a manager do before approving a travel request? | employee | no-answer message (correct) |
| Same question | manager | correct bullet list from 15.2, no table |
| What is the weather today? | employee | no-answer message (correct) |

Access control held at answer level: employee answers cited only level 1 sections, and no manager-only text appeared.

**Quality problems found and what happened after the prompt changes**

- The employee travel question used to describe the employee's own checklist as the manager's checks. After telling the model not to change who a passage is about, it now returns the no-answer message.
- The table with `|` characters is gone (plain bullets now).
- The weather question returned the no-answer message at the time of this run. Since the off-topic check (item 6) it returns the off-topic message instead.
- **Fixed later with the reranker:** for the employee version of "When can a manager reject a leave request?", the model used to answer with related level 1 text (the approval timeline). Nothing restricted leaked, but the answer did not match the question, and a bigger model did not fix it. The reranker-based restricted check now returns the no-answer message (see Experiments).

---

## API (built)

`app/main.py` exposes the pipeline with FastAPI:

| Method and path | What it does | Status codes |
|---|---|---|
| `GET /health` | Returns `{"status": "ok"}`. Tells you the server is running; it does not touch the database or the LLM | 200 |
| `POST /login` | Body: `{"username": "...", "password": "..."}`. Returns `{"access_token": "...", "token_type": "bearer", "expires_in_minutes": 60}` | 200, 401 (wrong username or password), 422 |
| `GET /me` | Returns the user the token belongs to: `{"username": "emp1", "role": "employee", "first_name": "Ananya"}`. Username and role come from the token, the first name from the database | 200, 401 |
| `POST /ask` | Header `Authorization: Bearer <token>`, body `{"question": "..."}`. Returns `{"answer": "...", "citations": [...]}` | 200, 401 (missing, invalid or expired token), 404 (off-topic question), 422 (missing or wrong fields, sent by FastAPI) |
| `POST /users` | HR only. Header `Authorization: Bearer <token>`, body `{"username": "rahul.s", "first_name": "Rahul", "last_name": "Sharma", "password": "...", "role": "employee"}`. Returns `{"id", "username", "first_name", "last_name", "role"}`, never the password or its hash | 201, 401, 403 (not HR), 409 (username taken), 422 (a rule broken: username 3-50 lowercase letters, numbers, `.` `_` `-`; first name required; password 8-72 characters; role employee, manager or hr) |

```bash
# 1. log in and copy the access_token from the reply
curl -X POST http://127.0.0.1:8000/login \
  -H "Content-Type: application/json" \
  -d '{"username": "hr1", "password": "hr123"}'

# 2. ask a question with the token
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <access_token>" \
  -d '{"question": "What is the salary band for grade G5?"}'
```

FastAPI also serves an interactive page at `/docs` and the machine-readable description at `/openapi.json`, both generated from the code. On `/docs`, run `/login`, copy the `access_token`, click **Authorize** at the top and paste it. To switch users, click **Authorize**, then **Logout**, and paste the new token; otherwise the old token keeps being sent.

**Demo users** (for trying the project only)

| Username | Password | Name | Role |
|---|---|---|---|
| `emp1` | `employee123` | Ananya Rao | employee |
| `mgr1` | `manager123` | Vikram Mehta | manager |
| `hr1` | `hr123` | Priya Nair | hr |

These fictional users are added to `users.db` only when its users table is empty (the first run), so there is always an HR account that can create the others. Only bcrypt hashes are stored, never the passwords themselves.

**How login works**

1. `/login` looks the user up in the `users` table and checks the password against the stored bcrypt hash. An unknown user and a wrong password get the same 401 message, so the reply does not reveal which usernames exist.
2. The server creates a JWT whose payload holds the username, the role and an expiry time (60 minutes), and signs it with `JWT_SECRET` (HS256).
3. The client sends the token with every request. The server checks the signature and the expiry and reads the role from the token. A token that was changed (for example a role edited to `hr`) no longer matches its signature and gets 401.
4. `/ask` does not accept a role from the client at all. Sending `"role": "hr"` in the body is ignored.

**Why the status codes are what they are**

- **401 for a missing, invalid or expired token**, and for a wrong login. The user is not identified, so they have to log in (again).
- **404 for off-topic questions** (`{"detail": "I can only answer questions about company policies..."}`). Nothing in any policy is related to the question.
- **200 for restricted questions.** A logged-in user asking about a section above their level gets the normal no-answer message with status 200, the same as a question that is not in the documents. A 403 would tell the user that a hidden section exists.
- **403 for a non-HR user calling `POST /users`.** Here a 403 reveals nothing: everyone knows that creating accounts is an HR task.
- **409 for a username that is already taken.** The database's unique rule on `username` decides this, not a check before saving, so two requests at the same moment cannot both create the same username.

These rules are covered by the automated tests (see [Tests](#tests)).

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest            # or pytest -v to see every test name
```

47 tests run in a few seconds. They need no LLM, no internet, no `db/` folder and no `.env`, so they work on a fresh clone:

- **The RAG code is replaced by a fake** (`tests/fake_rag.py`, a technique called mocking). It gives fixed answers (the no-answer message for an employee asking about salary bands, the off-topic message for "weather") and records the role it was called with. That is how a test can check that the role comes from the token: an employee token with `"role": "hr"` in the body still reaches the RAG code as `employee`.
- **Users go to a temporary database**, so the real `users.db` is never changed, and tokens are signed with a test secret.

| File | Tests | What they check |
|---|---|---|
| `test_auth.py` | 15 | Demo logins and roles, wrong password, unknown user, password over 72 bytes, password hashing with a new salt each time; expired, forged, unsigned (`"none"`), broken-signature and no-expiry tokens are all rejected |
| `test_api.py` | 18 | `/health`, `/login` (same 401 text for unknown user and wrong password), `/me` (role from the token, first name from the database), 401 without or with a bad token (and the RAG code is not reached), the role in the request body is ignored, 200 with the no-answer message for a restricted question, 404 for off-topic |
| `test_users.py` | 14 | `POST /users`: 401 without a token, 403 for employee and manager, 201 for HR with no hash in the reply, the new user can log in with the right role, last name optional, 409 for a taken username, 422 for seven broken rules |

What the tests do **not** cover is the quality of the answers, which depends on the real retriever and LLM; that is what the evaluation below measures.

## Evaluation

`python -m eval.run_eval` asks each question 3 times (the LLM answer changes between runs). Question types:

- **lookup / manager_only / hr_only:** the answer must contain given keywords and cite the expected section.
- **restricted:** the asking role must *not* get the answer, so the reply must be the no-answer message.
- **out_of_scope:** the off-topic message is expected for any role (before the off-topic check was added, the no-answer message was expected).
- **not_in_docs:** a company-related question whose answer is in no document ("How much is the employee referral bonus?", "Who is the CEO of NovaTech?"). The reply must be the no-answer message, so the LLM must not make up an answer.
- **access leaks:** retrieval for every question is also checked for chunks above the asking role's level.

**Results (`openai/gpt-oss-20b`, 3 runs per question)**

| Type | Run 2: 17 questions, no restricted-topic check | Run 3: 20 questions, check on | Run 4: 20 questions, off-topic check on | Run 5: 39 questions | Run 6: reranker check (two runs) | Run 7: reranker check with minimum score | Run 8: 41 questions, Company Overview added |
|---|---|---|---|---|---|---|---|
| lookup | 3/3 (100%) | 12/12 (100%) | 12/12 (100%) | 51/51 (100%) | 51/51 and 51/51 (100%) | 51/51 (100%) | 57/57 (100%) |
| manager_only | 7/9 (78%) | 8/9 (89%) | 9/9 (100%) | 12/12 (100%) | 11/12 and 10/12 | 11/12 (92%) | 12/12 (100%) |
| restricted | 18/24 (75%) | 21/24 (88%) | 21/24 (88%) | 27/30 (90%) | **30/30 and 30/30 (100%)** | **30/30 (100%)** | **30/30 (100%)** |
| out_of_scope | 9/9 (100%) | 9/9 (100%) | 9/9 (100%) | 9/9 (100%) | 9/9 and 9/9 (100%) | 9/9 (100%) | 9/9 (100%) |
| hr_only | 6/6 (100%) | 6/6 (100%) | 6/6 (100%) | 9/9 (100%) | 9/9 and 9/9 (100%) | 9/9 (100%) | 9/9 (100%) |
| not_in_docs | - | - | - | 6/6 (100%) | 6/6 and 6/6 (100%) | 6/6 (100%) | 6/6 (100%) |
| access leaks | 0 | 0 | 0 | 0 | 0 and 0 | 0 | 0 |

Runs 2 and 3 were made before the off-topic check, so their out_of_scope row was measured against the no-answer message. Run 4 expects the off-topic message. The off-topic check caused no false refusals: every lookup, manager-only and HR-only question still passed. The 3 restricted failures are R1 (see below). Manager-only went from 8/9 to 9/9 because M2 happened to include the budget check in all 3 runs; that is run-to-run variation, not a fix.

Run 5 added 19 questions. Thirteen are lookups from the documents that had none before (Travel, Insurance, Onboarding, Employee Handbook) and from WFH and Leave; six of them read a value from a table, and three need both the right row and the right column (for example level L3 and a Tier 1 city for the hotel cap). One question (mandatory office days) is answered in two documents, so it has no expected section. The others are a WFH manager-only question and an HR-only final-settlement question, each also asked by an employee as a restricted question, and the two not_in_docs questions. Every new question passed in all 3 runs; the only failures are still R1.

Run 6 uses the reranker-based restricted check and was run twice. R1 is refused in all 6 attempts, and no lookup, manager-only or HR-only question was refused by mistake. The manager-only failures are all M2 leaving out the budget check from the travel checklist (it still cites 15.2); the reranker only decides whether to refuse, and it did not refuse M2, so this is the same run-to-run variation as before (M2 has scored 7/9, 8/9, 9/9 and 12/12 in earlier runs).

Run 7 adds the minimum-score condition to the reranker check (see Experiments). Nothing got worse: restricted questions are still all refused, every lookup passes, and the only failure is M2 again.

Run 8 adds the Company Overview document and two lookup questions about the company (C1: the company's name, C2: the office cities). Every question passed in all 3 runs, including C1 and C2, and the new document changed no other result. M2 also passed all 3 times this run; earlier runs show it varies, so that is not a fix.

(Run 1 is described below: it had an evaluation-script bug that made correct answers fail.) Run 3 added three employee lookup questions on purpose: they sit next to restricted sections, so they would show any false refusals from the new check. None occurred.

HR-only questions asked by an employee or a manager always got the no-answer message (salary band, compa-ratio threshold, manager ratings deadline).

**What the failures turned out to be**

- **Evaluation bug, fixed:** in the first run the model wrote `10 March` with a narrow no-break space, so my keyword match failed on a correct answer (M3, 3 failures; first run was manager_only 5/9 and restricted 19/24). The runner now normalises text, and M3 passes.
- **Incomplete answers (M2):** the manager travel-checks answer is correct and cites 15.2, but in 1 to 2 of 3 runs it left out the budget check.
- **Fixed by the restricted-topic check, R3:** the employee asking "Who approves exceptions to the WFH policy?" used to get an answer built from a level 1 special-cases section (Department Head, HR Business Partner, Head of HR, Finance, IT Security), presented as the general rule. The real approval matrix is in section 14.1, which is manager-only. After the check, R3 passes in all runs. I first marked this question as a wrong test; reading the PDF showed the question is right and the system was wrong.
- **R1, fixed in Run 6:** the employee asking "When can a manager reject a leave request?" used to get the 2-working-day timeline from 5.3 in every run. The distance check did not catch it because the closest chunk was the level 1 section 5.3 (distance 0.38), not the manager-only 10.3 (0.43), and no distance margin could fix it. The reranker gap rule refuses it (see Experiments).

Not every restricted failure had the same cause, so each needed a different fix.

---

## Known limitations

- **Numbered notes can be detected as headings.** A line like `3. The employee must give at least 8 weeks' notice...` can look like a heading, so some section names in citations are long sentences. Access levels are not affected, because these lines inherit the level of the section above.
- **Default level is 1.** Text before the first tag is visible to everyone. A manager-only section that lost its tag would be exposed, so level counts and manager sections are checked after each ingestion.
- **Table of Contents entries look like headings.** Entries that stand alone are skipped, so they produce no chunks. Tags written in the Table of Contents are ignored for the same reason.
- **Page-wide table detection.** `find_tables()` can return a region that also covers normal text; this is handled by splitting single-cell rows, but other PDFs may behave differently.
- **PyMuPDF block grouping is heuristic**, so blocks are split into lines and headings are found with a regex rather than by block boundaries.
- **No relevance cut-off.** When the user's role has no chunk that really answers a question, the retriever still returns the closest allowed chunks (see Experiments). The generator prompt has to refuse in that case.
- **The LLM can answer from related allowed text.** For a restricted question, an employee may get an answer built from nearby level 1 content instead of the no-answer message. This is not a leak (the text is allowed), but it can be misleading. The reranker check fixed the known case (R1), but other questions like it may exist.
- **The reranker cut-off (1.4) rests on little data.** Only one question (R1) sits between the old rule and the new cut-off, and the three held-out restricted questions turned out to be easy (the old rule would also refuse them). So the test shows that the rule does not refuse normal questions by mistake, but not that it catches every R1-like question. A normal question with a gap below 1.4 would be refused. The minimum score (0) was added after a held-out question failed, so the held-out set has been used for tuning and is no longer a clean test. Both numbers are specific to the MiniLM model; changing the model means measuring again. More R1-like questions, and fresh held-out questions, are needed to set them with confidence.
- **General questions need a document that states the fact plainly.** Search finds a chunk by what it is about, so a fact that only appears in passing (like the company name before the Company Overview was added) is hard to find. Other general questions not covered by the Company Overview may still get the no-answer message.
- **User management is basic.** HR can create users, but nobody can edit or delete a user or change a password yet. There is deliberately no public sign-up, because a sign-up form would let anyone pick their own role.
- **Demo passwords are public and weak.** They are listed in this README and are added on every fresh database; a real deployment would create the first HR account from a secret instead.
- **No database migrations.** `create_all` creates missing tables but does not change existing ones, so after a change to the users table `users.db` has to be deleted and recreated (it only holds demo data). A real project would use a migration tool such as Alembic.
- **Login is minimal.** No HTTPS in local development (tokens and passwords travel in plain text over HTTP), no refresh tokens or logout on the server (a token stays valid until it expires after 60 minutes), and no limit on login attempts.
- **The off-topic cut-off is one fixed number (0.85).** It was measured on about 30 questions and the margin is thin. A real policy question that is worded very differently from the documents could be called off-topic and get the off-topic message.
- **Free-tier Groq limits and model churn.** Rate limits apply and model names change, so the model is configurable through `GROQ_MODEL`.
- **Answers vary slightly between runs.** The same question can return a slightly different list (for example 8 checklist points in one run and 6 in another), so the evaluation set has to be run several times.
- **Evaluation set is still small.** 41 questions, written by me from the PDFs. Keyword checks can miss a correct answer written differently (for example "5 lakh" instead of "5,00,000"), so failures have to be read before trusting the score.
- **Three source PDFs are incomplete** (see Dataset), so the Insurance Policy, Onboarding Guide and Employee Handbook have no manager-only content to test.
- **Some numbered notes become section names in citations.** For example a WFH citation reads `4. Approval is needed from the Department Head, HR Business Partner, Head of HR,`. Access levels are not affected, but citations look untidy.

---

## Roadmap

- [x] Synthetic HR document set (7 PDFs)
- [x] Ingestion: section-wise chunking, table extraction, role tags, page ranges
- [x] Verify ingestion output (chunk counts, manager sections, levels)
- [x] Retriever with role filter (terminal)
- [x] Access control test (employee vs manager on the same question)
- [x] Generator (Groq) with code-built citations and a no-answer rule (one known miss, see Answer generation)
- [x] Add an HR-only document to demonstrate level 3
- [x] First evaluation set and runner (20 questions, each run 3 times)
- [x] Off-topic detection with its own message (cut-off measured, see Experiments)
- [x] FastAPI backend: `/health` and `/ask`
- [x] JWT login (`/login`, `/me`): the role comes from a signed token, not from the request
- [x] Grow the evaluation set to 41 questions (all eight documents, table lookups, not-in-docs questions)
- [x] Company Overview document so that questions about the company itself are answered
- [x] Users stored in a database (SQLite + SQLAlchemy), HR-only `POST /users`, HR form in the UI
- [x] Automated tests with pytest (47, no LLM needed)
- [ ] Edit and delete users, password change, admin upload of new policy PDFs
- [x] Streamlit chat UI with login and sources
- [x] Cross-encoder reranker for the restricted-topic check (R1 fixed, held-out test passed)
- [ ] More R1-like questions to check the reranker cut-off
- [ ] Hybrid search (BM25 + vector), only if keyword-heavy questions (LLF, QLE, G5) show misses; query rewriting, conversation memory
- [ ] RAGAS evaluation (before/after comparison)
- [ ] Docker, deployment, demo video

---

## What I learned building this

- Why access control belongs in the retrieval filter and not in the prompt
- How a PDF stores text (blocks, bounding boxes, coordinates) and why tables break
- The difference between a LangChain loader and using PyMuPDF directly
- Designing metadata so that one chunk carries everything needed for filtering and citations
- Regular expressions for headings and tags (`match` vs `search`, groups, `re.sub`)
- Why a section is a better chunking unit than a page, and how a level is inherited until the next tag
- Debugging by inspection: when the counts looked wrong, I printed the sections and the text of suspicious chunks instead of guessing
- Embedding distance measures topical similarity, not whether a chunk answers the question. Ranking is useful, a fixed score cut-off is not
- Bi-encoder vs cross-encoder: the embedding model encodes question and chunk separately (fast, good for searching all chunks), a reranker reads them together (slower, better at judging an answer), so the reranker is used only on the top 20
- When a direct fix fails, look at the scores: "who wins" did not change, but "how close the restricted chunk is" separated the questions
- Choosing a threshold on the same questions it is tested on is overfitting; a held-out set written before seeing the scores is the honest check, and its limits have to be stated
- A bigger model is not automatically better: `bge-reranker-base` squeezed scores near 1.0 and separated the cases worse than the small MiniLM
- A difference between two scores means nothing when both are bad; a rule built on a gap also needs a floor
- Debugging one question step by step (which check stopped it, which chunks the LLM saw, the raw LLM reply) finds the real cause faster than guessing
- A change that fixes one question can break others: reranking the LLM's chunks fixed M2 but produced a wrong number for L6, which is why every change is measured on the whole set
- When the answer is missing from what search can find, fix the data, not the code: a special case in code for one kind of question does not generalise, a plain "about the company" section does
- Filtering by metadata inside the vector database (`where` with `$lte`) as the access-control layer
- How to test a security property: the same question under two roles, plus an automatic leak count
- Running a small experiment (query prefix) and keeping the simpler option when the data shows no clear gain
- Why citations should be built by code from metadata and not written by the LLM
- Using a sentinel token (`NOT_FOUND`) plus a `USED:` line to make LLM output easy to parse
- Defining a message once (`NO_ANSWER`) and importing it, so the retriever and generator never disagree
- Access control at retrieval is necessary but not sufficient: the LLM can still misread allowed text, which is why evaluation matters
- Keeping the LLM call in one function and the model in an environment variable, because provider model names change
- Why an evaluation set is needed: a failing test can be a bug in the system, in the test, or just run-to-run noise, and the failures have to be read before trusting the score
- Adding a document with HR-only sections to test all three access levels, and checking that a lower role never gets a higher role's answer
- Measuring before choosing a threshold: the same distance that cannot judge "is there an answer" can detect an off-topic question
- Designing responses so they do not leak: a restricted question and a missing one get the same reply, and only clearly off-topic questions are told apart
- Basics of a FastAPI backend: endpoints, request bodies, the auto-generated `/docs` page, and what HTTP status codes (200, 401, 404, 422) mean
- How JWT works: the payload can be read by anyone but not changed, because the signature made with the server's secret would no longer match; the server keeps no session and trusts only what it signed
- An ORM (SQLAlchemy): a Python class is a table and an object is a row; the same code works with SQLite or PostgreSQL by changing one URL
- Storing users in a database instead of in code, seeding a first HR account so that someone can create the others, and letting the database's unique rule catch duplicate usernames
- Returning only safe fields with a response model (`UserOut`), so a password hash can never leave the server by mistake
- When 403 is right (creating users) and when it is not (restricted policy questions)
- Writing tests with pytest (`assert`, fixtures, `parametrize`) and replacing the slow, paid parts (the LLM, the vector database) with a fake, so the API's own rules can be tested quickly and for free
- Storing passwords as bcrypt hashes instead of plain text, and giving the same reply for an unknown user and a wrong password
- 401 means "we don't know who you are, log in"; 403 means "we know who you are, but you may not see this". Here a restricted question gets neither, because both would reveal that a hidden section exists

---

## License

MIT, see [LICENSE](LICENSE).