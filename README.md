# AI Video Interviewer

An AI that parses a real JD + resume + GitHub repos into a recruiter-approved question plan, joins a LiveKit video call as a face + voice (Gemini Live + a 2D lip-synced avatar), interviews the candidate live with adaptive follow-ups and instant barge-in, produces an evidence-quote-backed scorecard, and exposes everything through an MCP server for Claude Desktop.

JD chosen: **#1 — Junior AI Engineer, Northwind Labs, Karachi (0–2 yrs)**. Stack is locked in `PRD.md` §2 (LangGraph + SQLite checkpointer, Gemini Live pinned to `gemini-2.5-flash-native-audio-preview-12-2025`, Groq for offline parsing/scoring, fastmcp, reportlab).

## Reliability and evaluation

- **Human approval before anything runs:** the prep pipeline is a LangGraph graph with a `SqliteSaver` checkpointer. It pauses at a human-in-the-loop gate where a recruiter approves, edits or rejects the question plan, and a dropped session resumes from the same `thread_id` (`src/graph.py`, details in `ARCHITECTURE.md`).
- **Guardrails:** a two-layer filter (regex first, then a Groq classifier for indirect phrasings) blocks banned interview topics such as age, religion or marital status (`src/guardrails/banned_questions.py`). A "no quote, no score" check rejects any scorecard competency whose evidence quote is not found in the transcript (`src/guardrails/evidence_check.py`).
- **Evals with hard cases:** `evals/run_evals.py` scores five synthetic personas (strong, nervous, average, bluffer, weak). The scorer put strong first and weak last, but ranked the confident **bluffer second**, above average and nervous, in both runs. `evals/results.md` reports this failure and why the evidence check cannot catch it (it checks that a quote is real, not that the answer is correct), instead of tuning the rubric to pass.
- **Measured latency:** barge-in (from the candidate starting to speak to the agent going quiet) was measured in live sessions at 24 to 624 ms over 4 interrupts, all under the 1200 ms target (`output/interrupt_latency.json`).
- **Known limits stated plainly:** no tool calls during the live call (a deliberate tradeoff for stability), a pinned Gemini Live model, and an amplitude-driven rather than phoneme-driven avatar. See `ARCHITECTURE.md`.
- **Tests:** pytest covers the guardrails, the scorer and the MCP server (`tests/`).

## Setup (from a clean clone)

1. **Clone + enter**
   ```bash
   git clone https://github.com/siedaa/AI-Video-Interviewer.git
   cd AI-Video-Interviewer
   ```
 

2. **Create the venv**
   ```bash
   python -m venv .venv
   # Windows:  .\.venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   ```

3. **Install + configure keys**
   ```bash
   pip install -r requirements.txt
   # Windows:  copy .env.example .env
   # macOS/Linux: cp .env.example .env
   ```
   Fill the 6 keys in `.env` (`GOOGLE_API_KEY`, `GROQ_API_KEY`, `GITHUB_PAT`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `LIVEKIT_URL`). `.env` is gitignored — only names are committed.

4. **Prep + approval**
   ```bash
   python run_prep.py            # JD + resume + GitHub -> output/prep/*.json (direct pipeline)
   python run_graph.py           # same pipeline as a LangGraph with a HITL pause; approve/edit/reject
   ```
   Both write `output/prep/{jd,resume,github,question_plan}.json`. `run_graph.py` is the graded path (real pause, checkpointer on `checkpoint.db`).

5. **Run everything else**
   ```bash
   python scripts/make_join_token.py     # prints a join URL (room + agent dispatch baked in)
   python -m http.server 8000 --directory src/realtime   # serve room.html (mic needs http, not file://)
   python -m src.realtime.agent dev      # worker joins the room, greets the candidate, interviews
   python mcp_server/server.py           # MCP server (stdio) for Claude Desktop
   python evals/run_evals.py             # run the 5 eval personas through the scorer (--reuse skips re-scoring)
   ```

## Project structure

```
src/            # graph.py (LangGraph), agents/, realtime/ (agent + avatar + room.html), guardrails/, schemas.py
mcp_server/     # fastmcp stdio server (5 tools) + Claude Desktop registration README
prompts/        # ITERATION_NOTES.md (v1->v2 bug log)
evals/          # personas/, run_evals.py, results.md
inputs/         # jd.txt, resume.pdf (untracked)
output/         # prep/, transcript.json, scorecard.json, interrupt_latency.json
docs/           # screenshots (MCP-in-Claude-Desktop proof)
tests/          # pytest: guardrails, scorer, MCP server
scripts/        # verify_keys.py, test_gemini_live.py, make_join_token.py
```

Key docs: `ARCHITECTURE.md` (graph diagram, state object, measured latency, limitations), `SUBMISSION.md` (one-page submission), `PRD.md` (status + phase tracker).
