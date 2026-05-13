# Lab24 Phase 0

This project uses Groq only as the external LLM provider. OpenRouter has been removed from Lab24 configuration, scripts, and workflow assumptions.

Lab18 is used only as a data/reference source for Lab24. Do not refactor Lab18 behavior unless a later phase explicitly requires it.

## Environment

Required variable:

- `GROQ_API_KEY`

Default model:

- `llama-3.3-70b-versatile`

Groq model defaults are configured through:

- `GROQ_CHAT_MODEL`
- `GROQ_JUDGE_MODEL`
- `GROQ_GUARD_MODEL`

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy the environment template:

```powershell
copy .env.example .env
```

Never commit `.env` or real API keys.

In later phases, the guard model will use Groq prompt-based classification unless a dedicated safety model is added later.
