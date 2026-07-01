# Headroom

A local web app version of your Headroom notebook: Groq-backed prompting with
two modes (General / RAG) and two methods (Normal / Compressed), a file
manager for RAG sources, and a Performance dashboard comparing token usage
between the two methods.

This is phase 1 — a Flask app you run and test on your own machine. Once
you've poked at it and we've ironed out anything you want changed, the plan
is to wrap this same backend into a desktop `.exe` (see "What's next" below).

## 1. Install

You need Python 3.10+ installed. Then, from this folder:

```bash
pip install -r requirements.txt
```

Notes on first run:
- `sentence-transformers` will download the `all-MiniLM-L6-v2` embedding
  model (~90 MB) from Hugging Face the first time you upload a file or ask a
  RAG question. Needs internet once; it's cached after that.
- `tiktoken` downloads its tokenizer file the first time it's used. Also
  one-time, also needs internet.
- Talking to Groq always needs internet (it's a cloud API), so this app is
  not meant to run fully offline — only the *first-time downloads* are the
  extra one-off requirement.

## 2. Run

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## 3. Using it

- **Settings**: paste your Groq API key, optionally change the model
  (defaults to `openai/gpt-oss-20b`, same as the notebook) and the RAG
  top-k. There's also a "Test API" box to fire a one-off prompt and see the
  raw answer + token usage, separate from your real history.
- **General Prompting**: pick Normal or Compressed, type a prompt, run it.
- **RAG**: upload `.txt`/`.md` files on the right (delete them there too).
  Pick a file from the dropdown before sending — if you don't, you'll get a
  "please select a file" warning instead of a request going out.
- **Performance**: every prompt you run (General or RAG, either method)
  gets logged here automatically — average prompt tokens for Normal vs.
  Compressed, a reduction percentage, a token-over-time chart, and a
  deletable history table. Deleting a row (or hitting "Clear all")
  immediately recomputes the dashboard.

Your API key, model choice, uploaded files, and history all persist in the
`data/` folder next to this app, so they survive a restart.

## How it maps to the notebook

| Notebook piece | Where it lives now |
|---|---|
| `detect_type`, `kompress`, `code_compress`, `json_compress`, `headroom_compress`, `compress_context` | `headroom_core.py` (unchanged logic) |
| `chunk_text`, embedder + FAISS index, `retrieve` | `headroom_core.py` `HeadroomEngine` |
| `call_llm`, `general_normal/headroom`, `rag_normal/headroom` | `HeadroomEngine.run(...)` |
| CSV logger / dashboard / subject menu | `data/history.json` + the Performance tab + the file dropdown |
| Hardcoded `GROQ_API_KEY` | Removed — now entered in the Settings tab and saved to `data/config.json` |

⚠️ Your original notebook had a real Groq key hardcoded in it. Please rotate
that key in your Groq dashboard if you haven't already — it's no longer used
anywhere in this app, but it was exposed in the file you shared.

## What's next: packaging into a `.exe`

Once you've tried this and confirmed the behavior/UI is what you want, the
next step is wrapping it as a desktop app:

1. Swap the CDN-loaded Chart.js / fonts for locally bundled copies (so the UI
   itself doesn't depend on internet — the Groq calls and first-run model
   downloads still will).
2. Wrap the Flask server with `pywebview` so it opens as a native window
   instead of a browser tab.
3. Use `PyInstaller` to bundle it into a single `.exe`.

Step 3 has to be run **on a Windows machine** — PyInstaller builds for the
OS it's running on, and I don't have a Windows environment here to produce
the binary for you. I can write the full build script and walk you through
running it (or running it on a free Windows VM) once we get there.

## Things you might want to add later

A few natural extensions, since you mentioned more add-ons coming:
- Support more file types for RAG (PDF, DOCX) — currently `.txt`/`.md` only.
- Multi-file RAG (answer across several files at once instead of one).
- Streaming responses instead of waiting for the full answer.
- Export history to CSV (the notebook had this — easy to re-add as a button).
