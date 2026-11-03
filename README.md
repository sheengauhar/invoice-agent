# Invoice Action Agent

An AI-powered, evidence-based invoice decision engine built with **Python, FastAPI, SQLite and Large Language Models (LLMs)**.

The application analyses invoice claim packages, evaluates supporting evidence, and generates structured action proposals. It follows an approval-gated workflow in which proposed actions must be explicitly accepted or rejected before accepted actions are recorded as execution receipts.

## Overview

The Invoice Action Agent is designed to automate parts of the accounts payable decision-making process while maintaining validation, traceability and human oversight.

Given a batch of invoice packages, the agent uses an LLM to analyse the available documents and supporting evidence, identify relevant facts, and recommend an appropriate action.

It supports five possible invoice actions:

- `settle_invoice` – Propose settlement when the invoice is valid, reconciled and within the permitted approval limit.
- `request_approval` – Request higher-level approval when the invoice exceeds delegated authority.
- `hold_invoice` – Temporarily hold payment pending verification.
- `reject_duplicate` – Identify invoices that have already been paid.
- `open_exception` – Flag conflicting or inconsistent records for further investigation.

The system does not automatically execute proposed actions. It waits for an explicit acceptance or rejection before generating execution receipts.

## Architecture and Workflow

The application follows an AI-assisted decision and approval workflow:

1. **Invoice Input:** Receives batches of invoice claims and their supporting documents through an A2A-compatible API.
2. **AI Analysis:** Sends invoice packages to an OpenAI-compatible LLM endpoint for evidence-based evaluation.
3. **Decision Validation:** Validates the generated proposals, including action types, invoice facts, evidence references and rationale.
4. **Action Proposals:** Returns structured proposals containing the recommended action, extracted facts, evidence references and explanation.
5. **Approval Handling:** Accepts a continuation containing explicit acceptance or rejection results for every proposed action.
6. **Receipt Generation:** Generates execution receipts only for accepted actions.
7. **Persistence:** Stores tasks, messages, decision caches and workflow state in SQLite.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| API Framework | FastAPI |
| AI Integration | OpenAI-compatible LLM API |
| Database | SQLite |
| Data Persistence | SQLite transactions and WAL mode |
| API Protocol | Agent2Agent (A2A) |
| Testing | pytest |
| Deployment | Render |

## Key Features

### Evidence-Based Decision Making
- Analyses invoice packages using an LLM.
- Identifies the controlling evidence relevant to the current invoice.
- Extracts structured invoice information, including vendor name, invoice number, amount and currency.
- Requires supporting evidence references and an explanatory rationale for every proposal.

### Validation and Reliability
- Validates AI-generated proposals before accepting them.
- Restricts recommendations to five predefined invoice actions.
- Checks evidence references against the supplied invoice package.
- Validates invoice facts and structured response fields.
- Includes retry and fallback handling for model calls and invalid responses.

### Approval-Gated Execution
- Separates AI recommendations from actual action acceptance.
- Requires an explicit result for every proposed action.
- Generates receipts only for accepted actions.
- Preserves the relationship between proposals and their corresponding results.

### Persistence and Idempotency
- Uses SQLite for persistent task and message storage.
- Implements message-level idempotency to prevent duplicate processing.
- Uses transactional database operations to handle concurrent updates.
- Includes reservation handling to prevent duplicate AI processing across server processes.
- Caches AI decisions using canonicalised invoice data and policy revisions.

### API and Protocol Support
- Provides A2A-compatible HTTP endpoints.
- Supports task creation, retrieval, listing and cancellation.
- Exposes an agent card describing the agent's capabilities and supported interfaces.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/.well-known/agent-card.json` | Agent capability discovery |
| POST | `/a2a/message:send` | Submit invoice batches or action results |
| GET | `/a2a/tasks` | Retrieve tasks |
| GET | `/a2a/tasks/{id}` | Retrieve a specific task |
| POST | `/a2a/tasks/{id}:cancel` | Cancel a task |

A2A requests require the `A2A-Version: 1.0` header and Bearer authentication.

## Project Structure

```text
invoice-agent/
│
├── main.py              # FastAPI application and A2A endpoints
├── invoice_ai.py        # LLM integration and decision validation
├── storage.py           # SQLite persistence and transaction handling
├── requirements.txt     # Python dependencies
├── render.yaml          # Render deployment configuration
│
└── tests/
    ├── test_protocol.py
    ├── test_cross_process_reservation.py
    └── test_z_lifecycle_edges.py
```

## Local Setup

### Prerequisites
- Python 3.10 or later
- An OpenAI-compatible LLM API endpoint
- An API key for the chosen model provider, if required

### 1. Clone the repository

```bash
git clone https://github.com/sheengauhar/invoice-agent.git
cd invoice-agent
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Set the following environment variables:

| Variable | Description |
|---|---|
| `AI_BASE_URL` | Base URL of the OpenAI-compatible API |
| `AI_API_KEY` | API key for the model provider |
| `AI_MODEL` | Primary model identifier |
| `AI_MODEL_FALLBACK` | Optional fallback model |
| `A2A_BASE_URL` | Public A2A endpoint URL, including `/a2a` |
| `DB_PATH` | SQLite database file path |

Example (PowerShell):

```powershell
$env:AI_BASE_URL = "https://your-provider.example/v1"
$env:AI_API_KEY = "your-api-key"
$env:AI_MODEL = "your-model-name"
$env:A2A_BASE_URL = "http://localhost:8000/a2a"
$env:DB_PATH = "./ga3.sqlite3"
```

**Security:** Never commit API keys or other credentials to version control.

### 5. Start the application

```bash
uvicorn main:app --reload
```

The API will be available at:

```text
http://localhost:8000
```

Health check:

```text
http://localhost:8000/health
```

## Running Tests

The project includes automated tests covering API behaviour, protocol validation, task lifecycle handling, concurrency and persistence.

Run the test suite using:

```bash
pytest -v
```

## Deployment

The repository includes a `render.yaml` configuration for deploying the application on Render.

The deployment configuration specifies:
- Python runtime.
- Dependency installation.
- Uvicorn application startup.
- Health-check endpoint.
- Persistent storage for the SQLite database.
- Environment variables for AI integration and A2A configuration.

A persistent disk is configured for database storage. Deployment availability and persistent-disk requirements depend on the selected hosting plan.

## Engineering Considerations

The project explores several important aspects of building AI-enabled backend systems:

- Combining probabilistic LLM outputs with deterministic validation.
- Designing human-in-the-loop decision workflows.
- Maintaining consistency across concurrent requests.
- Implementing idempotent API operations.
- Preserving task state and execution history.
- Handling unreliable external model responses.

The emphasis is on making AI-generated decisions structured, evidence-backed, traceable and subject to explicit approval.

## Disclaimer

This is an academic software project and an experimental invoice decision engine. Its outputs are not a substitute for independent financial verification, organisational approval policies or professional accounting review.
