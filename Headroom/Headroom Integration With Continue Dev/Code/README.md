# Headroom v2

A tiny local server that does one thing: it sits between VS Code's
**Continue.dev** and whatever real LLM APIs you have keys for, compresses
every prompt that goes out (Groq, OpenAI, OpenRouter, Together, Ollama,
Anthropic, or any custom OpenAI-compatible endpoint), and exposes each
model you add as its own entry in Continue's model dropdown — the same
way Copilot/Augment show you Haiku, Sonnet, GPT-4o, etc.

## How it works

```
VS Code (Continue.dev sidebar)
   │  pick a model from the dropdown, e.g. "headroom · Groq 70B"
   ▼
Headroom (this app, http://127.0.0.1:5000/v1/chat/completions)
   │  compresses the prompt with headroom_core.py
   ▼
The real provider (Groq / OpenAI / OpenRouter / ... ) using YOUR api key
```

Continue.dev (and Copilot/Augment-style clients) only know how to talk to
an OpenAI-compatible `/v1/chat/completions` endpoint — they don't expose a
hook into their own request pipeline. So instead of trying to patch
Continue itself, Headroom runs its own tiny OpenAI-compatible server, and
every model you add to it shows up in Continue's dropdown pointed at this
server instead of the provider directly. Your API key stays on this
machine; Continue never sees it.

## Setup

```bash
pip install -r requirements.txt
python app.py
```

This opens a small web UI at `http://127.0.0.1:5000`. From there:

1. **Models tab** — pick a provider preset (or "custom"), give it a
   display label (this is what shows up in Continue's dropdown), paste
   the model id (e.g. `openai/gpt-oss-20b`, `llama-3.3-70b-versatile`,
   `claude-sonnet-4-6`) and your API key, then **Add model**. Repeat for
   as many models/providers as you want. Each one can be **Tested**,
   **Edited**, or **Deleted** from the same list.
2. **Continue.dev Setup tab** — copy the generated `models:` YAML block.
3. In VS Code, open the Continue.dev sidebar → model dropdown → gear icon
   next to "Local Config" → paste the YAML into the `~/.continue/config.yaml`
   that opens (global, so it works in every project you open — see notes
   below if you'd rather scope it to one project).
4. Reload Continue.dev / restart VS Code. Your models now appear in the
   dropdown as `headroom · <label>`, and every chat/edit/apply request
   that goes through them is compressed before it leaves your machine.
5. **Token Savings tab** — once you've used a model through Continue for
   a bit, this shows original-vs-compressed token counts, overall and
   per model.

## Global vs. project (.continue folder) config

You don't need to copy Headroom's own `.continue` folder anywhere — there
isn't one in this project. Continue.dev itself maintains:

- **Global**: `~/.continue/config.yaml` — auto-created the first time you
  use Continue, applies to every workspace you open. This is what you
  want for a Copilot-like "always available" setup, so paste the
  Headroom `models:` block here.
- **Workspace** (optional): a `.continue/config.yaml` (or
  `.continue/assistants/*.yaml`) file inside a specific project folder.
  This only applies while that folder is open and is merged on top of
  the global config — useful if you want a different model set for one
  particular repo.

Either way, only the `models:` YAML block needs to exist in that file —
not a full copy of this project.

## Project layout

```
app.py               Flask routes: Models CRUD/test + OpenAI-compatible /v1/*
headroom_core.py      Compression engine + multi-provider model manager
templates/index.html  Single-page UI: Models, Continue.dev Setup, Token Savings
data/                 config.json (models/settings) + history.json
```
