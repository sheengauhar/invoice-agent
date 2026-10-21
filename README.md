# GA3 Invoice Agent — hardened development version

This is a stronger implementation baseline, but it is **not certified against the grader**.
Do not use a Check/Save until you have tested the exact contract and completed an end-to-end run.

## Local setup (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:DB_PATH = ".\ga3.sqlite3"
$env:A2A_BASE_URL = "https://YOUR-SERVICE.onrender.com/a2a"
$env:AI_BASE_URL = "https://YOUR-OPENAI-COMPATIBLE-PROVIDER/v1"
$env:AI_API_KEY = "YOUR-KEY"
$env:AI_MODEL = "YOUR-MODEL"
python -m uvicorn main:app --reload
```

The model endpoint must support OpenAI-compatible chat completions and JSON response mode. Never commit API keys.

## Routes
- `GET /.well-known/agent-card.json`
- `POST /a2a/message:send`
- `GET /a2a/tasks`
- `GET /a2a/tasks/{id}`
- `POST /a2a/tasks/{id}:cancel`
- `GET /health`

## Critical notes
- Any non-empty Bearer token is treated as a separate principal. This matches the assignment's “every token is a separate user” rule; use a strong token for your own testing.
- SQLite transactions serialize cancel-vs-result updates even across server processes sharing the same persistent database.
- AI decisions are cached by canonical package JSON + policy revision. New action IDs are generated for each new task proposal.
- The result continuation is required to include exactly one result per proposal; only accepted results become receipt executions.
- The card uses `A2A_BASE_URL`; set it to the exact base URL submitted to the grader (including `/a2a`).
- Render persistent disks may require a paid service plan; confirm current availability/pricing before deployment.
- Validate A2A-specific envelope details and run all local tests before grading. A2A protocol conformance and hidden grader behavior have not been independently verified.
