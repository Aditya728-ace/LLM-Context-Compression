"""
headroom_core.py

Ported logic from the original Headroom.ipynb notebook:
 - type detection (json / code / text)
 - per-type compression (kompress, code_compress, json_compress)
 - the headroom router (headroom_compress / compress_context)
 - token counting (tiktoken)
 - RAG (sentence-transformers + faiss)
 - Groq calling

Everything is wrapped in a HeadroomEngine class instead of notebook globals so
it can be safely used inside a Flask app (multiple requests, persistence, etc).
"""

import os
import json
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Heavy imports are done lazily inside the engine so the app can start fast
# and so "general prompting only" usage never pays the RAG-model loading cost.

DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_TOP_K = 5
DEFAULT_CHUNK_SIZE = 250

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "for",
    "in", "and", "that", "this", "with"
}

CODE_SIGNALS = [
    "def ", "class ", "import ", "return ", "#include",
    "System.out", "console.log", "public static", "SELECT *"
]


# --------------------------------------------------------------------------
# Pure functions (no external services needed) - identical behaviour to the
# notebook, just organized as standalone functions so they're easy to unit
# test without an API key / network.
# --------------------------------------------------------------------------

def detect_type(text: str) -> str:
    text = text.strip()

    if text.startswith("{") and text.endswith("}"):
        return "json"
    if text.startswith("[") and text.endswith("]"):
        return "json"

    score = 0
    for signal in CODE_SIGNALS:
        if signal in text:
            score += 1

    if score >= 1:
        return "code"

    return "text"


def kompress(text: str) -> str:
    words = text.split()
    compressed = [w for w in words if w.lower() not in STOPWORDS]
    return " ".join(compressed)


def code_compress(code: str) -> str:
    lines = []
    for line in code.splitlines():
        line = line.strip()
        if line:
            lines.append(line)
    return "".join(lines)


def json_compress(text: str) -> str:
    try:
        obj = json.loads(text)
        return json.dumps(obj, separators=(",", ":"))
    except Exception:
        return text


def headroom_compress(text: str) -> dict:
    dtype = detect_type(text)

    if dtype == "json":
        compressed = json_compress(text)
    elif dtype == "code":
        compressed = code_compress(text)
    else:
        compressed = kompress(text)

    return {"type": dtype, "compressed": compressed}


def compress_context(chunks):
    compressed_chunks = []
    report = {"text": 0, "code": 0, "json": 0}

    for chunk in chunks:
        result = headroom_compress(chunk)
        report[result["type"]] += 1
        compressed_chunks.append(result["compressed"])

    context = "\n".join(compressed_chunks)
    return context, report


def chunk_text(text, chunk_size=DEFAULT_CHUNK_SIZE):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks


# --------------------------------------------------------------------------
# Engine - holds API key, model, RAG subjects (one per uploaded file) and
# wraps the notebook's call_llm / general_* / rag_* pipelines.
# --------------------------------------------------------------------------

class HeadroomEngine:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.uploads_dir = os.path.join(data_dir, "uploads")
        os.makedirs(self.uploads_dir, exist_ok=True)

        self.config_path = os.path.join(data_dir, "config.json")
        self.history_path = os.path.join(data_dir, "history.json")

        self.api_key = None
        self.model_name = DEFAULT_MODEL
        self.top_k = DEFAULT_TOP_K

        self._groq_client = None
        self._embedder = None
        self._tiktoken_enc = None

        self.subjects = {}   # name -> {"chunks": [...], "index": faiss.IndexFlatL2}
        self.history = []    # list of dicts, persisted to history.json
        self._next_id = 1

        self._lock = threading.RLock()

        self._load_config()
        self._load_history()
        self._rebuild_subjects_from_disk()

    # ---------------------------------------------------------------- config
    def _load_config(self):
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                self.api_key = cfg.get("api_key")
                self.model_name = cfg.get("model", DEFAULT_MODEL)
                self.top_k = cfg.get("top_k", DEFAULT_TOP_K)
            except Exception:
                pass

    def _save_config(self):
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump({
                "api_key": self.api_key,
                "model": self.model_name,
                "top_k": self.top_k
            }, f)

    def update_settings(self, api_key=None, model=None, top_k=None):
        with self._lock:
            if api_key is not None:
                self.api_key = api_key.strip()
                self._groq_client = None  # force re-init with new key
            if model:
                self.model_name = model.strip()
            if top_k:
                try:
                    self.top_k = int(top_k)
                except ValueError:
                    pass
            self._save_config()

    def status(self):
        return {
            "api_key_set": bool(self.api_key),
            "api_key_preview": (self.api_key[:6] + "..." + self.api_key[-4:]) if self.api_key else None,
            "model": self.model_name,
            "top_k": self.top_k
        }

    # --------------------------------------------------------------- history
    def _load_history(self):
        if os.path.exists(self.history_path):
            try:
                with open(self.history_path, "r", encoding="utf-8") as f:
                    self.history = json.load(f)
                if self.history:
                    self._next_id = max(h["id"] for h in self.history) + 1
            except Exception:
                self.history = []

    def _save_history(self):
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

    def add_history(self, record):
        with self._lock:
            record["id"] = self._next_id
            record["timestamp"] = datetime.now().isoformat()
            self._next_id += 1
            self.history.append(record)
            self._save_history()
            return record

    def delete_history(self, record_id):
        with self._lock:
            before = len(self.history)
            self.history = [h for h in self.history if h["id"] != record_id]
            self._save_history()
            return len(self.history) != before

    def clear_history(self):
        with self._lock:
            self.history = []
            self._save_history()

    def get_stats(self):
        """Aggregate stats for the performance dashboard, grouped by method."""
        normal = [h for h in self.history if h.get("method") == "normal"]
        compressed = [h for h in self.history if h.get("method") == "compressed"]

        def agg(rows):
            if not rows:
                return {"count": 0, "avg_prompt_tokens": 0, "avg_total_tokens": 0, "total_tokens": 0}
            pt = [r.get("prompt_tokens", 0) for r in rows]
            tt = [r.get("total_tokens", 0) for r in rows]
            return {
                "count": len(rows),
                "avg_prompt_tokens": round(sum(pt) / len(pt), 2),
                "avg_total_tokens": round(sum(tt) / len(tt), 2),
                "total_tokens": sum(tt)
            }

        normal_agg = agg(normal)
        compressed_agg = agg(compressed)

        reduction_pct = None
        if normal_agg["avg_prompt_tokens"] and compressed_agg["count"]:
            reduction_pct = round(
                (1 - compressed_agg["avg_prompt_tokens"] / max(normal_agg["avg_prompt_tokens"], 1)) * 100, 2
            )

        timeline = sorted(self.history, key=lambda h: h["timestamp"])

        return {
            "normal": normal_agg,
            "compressed": compressed_agg,
            "reduction_pct": reduction_pct,
            "timeline": [
                {
                    "id": h["id"],
                    "timestamp": h["timestamp"],
                    "method": h.get("method"),
                    "mode": h.get("mode"),
                    "prompt_tokens": h.get("prompt_tokens", 0),
                    "total_tokens": h.get("total_tokens", 0)
                } for h in timeline
            ]
        }

    # ----------------------------------------------------------- tokenizer
    def _get_tiktoken(self):
        if self._tiktoken_enc is None:
            import tiktoken
            self._tiktoken_enc = tiktoken.get_encoding("cl100k_base")
        return self._tiktoken_enc

    def token_count(self, text):
        enc = self._get_tiktoken()
        return len(enc.encode(text or ""))

    def token_report(self, original, compressed):
        original_tokens = self.token_count(original)
        compressed_tokens = self.token_count(compressed)
        reduction = round((1 - compressed_tokens / max(original_tokens, 1)) * 100, 2)
        return {
            "original_tokens": original_tokens,
            "compressed_tokens": compressed_tokens,
            "reduction": reduction
        }

    # -------------------------------------------------------------- embedder
    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
        return self._embedder

    # -------------------------------------------------------------- subjects
    def _rebuild_subjects_from_disk(self):
        """On startup, rebuild faiss indexes for any files left in uploads/."""
        if not os.path.isdir(self.uploads_dir):
            return
        for filename in os.listdir(self.uploads_dir):
            path = os.path.join(self.uploads_dir, filename)
            if not os.path.isfile(path):
                continue
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                self._index_subject(self._subject_name(filename), text)
            except Exception:
                continue

    @staticmethod
    def _subject_name(filename):
        name, _ext = os.path.splitext(filename)
        return name

    def _index_subject(self, subject, text):
        import faiss
        chunks = chunk_text(text)
        if not chunks:
            chunks = [""]
        embedder = self._get_embedder()
        embeddings = embedder.encode(chunks, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype=np.float32)

        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)

        self.subjects[subject] = {"chunks": chunks, "index": index}

    def add_file(self, filename, raw_bytes):
        with self._lock:
            text = raw_bytes.decode("utf-8", errors="ignore")
            safe_name = os.path.basename(filename)
            dest = os.path.join(self.uploads_dir, safe_name)
            with open(dest, "w", encoding="utf-8") as f:
                f.write(text)

            subject = self._subject_name(safe_name)
            self._index_subject(subject, text)
            return subject

    def delete_file(self, subject):
        with self._lock:
            self.subjects.pop(subject, None)
            # remove the underlying file regardless of original extension
            for ext in (".txt", ".md", ""):
                p = os.path.join(self.uploads_dir, subject + ext)
                if os.path.exists(p):
                    os.remove(p)
            return True

    def list_files(self):
        return [
            {"subject": name, "chunk_count": len(data["chunks"])}
            for name, data in sorted(self.subjects.items())
        ]

    def retrieve(self, query, subject, k=None):
        k = k or self.top_k
        if subject not in self.subjects:
            raise ValueError(f"Unknown file/subject: {subject}")

        embedder = self._get_embedder()
        emb = embedder.encode([query])
        emb = np.array(emb, dtype=np.float32)

        data = self.subjects[subject]
        k = min(k, len(data["chunks"]))
        D, I = data["index"].search(emb, k)
        return [data["chunks"][idx] for idx in I[0]]

    # ------------------------------------------------------------- groq call
    def _get_client(self):
        if not self.api_key:
            raise RuntimeError("No Groq API key set. Add one in Settings.")
        if self._groq_client is None:
            from groq import Groq
            self._groq_client = Groq(api_key=self.api_key)
        return self._groq_client

    def call_llm(self, prompt, model=None):
        client = self._get_client()
        response = client.chat.completions.create(
            model=model or self.model_name,
            messages=[{"role": "user", "content": prompt}]
        )
        return {
            "answer": response.choices[0].message.content,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens
        }

    def test_prompt(self, prompt, model=None):
        """Used by the Settings -> Test API panel."""
        return self.call_llm(prompt, model=model)

    # ------------------------------------------------------------ pipelines
    def general_normal(self, question):
        result = self.call_llm(question)
        return {"mode": "general", "method": "normal", **result}

    def general_compressed(self, question):
        compressed = headroom_compress(question)
        result = self.call_llm(compressed["compressed"])
        stats = self.token_report(question, compressed["compressed"])
        return {
            "mode": "general",
            "method": "compressed",
            "compression_type": compressed["type"],
            "compressed_prompt": compressed["compressed"],
            "compression_stats": stats,
            **result
        }

    def rag_normal(self, question, subject):
        chunks = self.retrieve(question, subject)
        context = "\n".join(chunks)
        prompt = f"""Context:

{context}

Question:

{question}

Answer based only on the context."""
        result = self.call_llm(prompt)
        return {"mode": "rag", "method": "normal", "subject": subject, "context": context, **result}

    def rag_compressed(self, question, subject):
        chunks = self.retrieve(question, subject)
        original_context = "\n".join(chunks)
        compressed_context, report = compress_context(chunks)

        prompt = f"""Context:

{compressed_context}

Question:

{question}

Answer based only on the context."""
        result = self.call_llm(prompt)
        stats = self.token_report(original_context, compressed_context)

        return {
            "mode": "rag",
            "method": "compressed",
            "subject": subject,
            "context": compressed_context,
            "context_report": report,
            "compression_stats": stats,
            **result
        }

    def run(self, mode, method, question, subject=None):
        """Single entry point used by the Flask route."""
        if mode == "general":
            if method == "normal":
                return self.general_normal(question)
            return self.general_compressed(question)

        if mode == "rag":
            if not subject:
                raise ValueError("subject is required for RAG mode")
            if method == "normal":
                return self.rag_normal(question, subject)
            return self.rag_compressed(question, subject)

        raise ValueError(f"Unknown mode: {mode}")

    # ------------------------------------------------------- judge / compare
    def judge_compare(self, question, normal_answer, compressed_answer,
                       reduction=None, original_tokens=None, compressed_tokens=None):
        """LLM-as-judge: scores both answers and gives a short verdict on
        whether the headroom (compressed) answer held up given the token
        savings. Returns sane fallback values if the judge call/parse fails,
        since this should never block showing the two real answers."""
        token_note = ""
        if reduction is not None:
            token_note = (
                f" Answer B's prompt used {reduction}% fewer tokens than Answer A's "
                f"({original_tokens} -> {compressed_tokens} tokens)."
            )

        judge_prompt = f"""You are evaluating two AI answers to the same question. Answer A came from the full, uncompressed prompt. Answer B came from a token-compressed ("headroom") version of the same prompt.{token_note}

Question:
{question}

Answer A (without headroom):
{normal_answer}

Answer B (with headroom):
{compressed_answer}

Score each answer from 0 to 10 for accuracy, completeness, and relevance to the question. Then write a short verdict, 2-3 sentences, stating whether headroom's compression preserved answer quality given the token savings.

Respond with ONLY raw JSON, no markdown fences, no extra commentary, in this exact shape:
{{"score_normal": <number 0-10>, "score_compressed": <number 0-10>, "verdict": "<2-3 sentence explanation>"}}"""

        try:
            result = self.call_llm(judge_prompt)
            raw = (result.get("answer") or "").strip()
            if raw.startswith("```"):
                raw = raw.strip("`")
                if raw.lower().startswith("json"):
                    raw = raw[4:].strip()
            parsed = json.loads(raw)
            return {
                "score_normal": round(float(parsed.get("score_normal", 0)), 1),
                "score_compressed": round(float(parsed.get("score_compressed", 0)), 1),
                "verdict": str(parsed.get("verdict", "")).strip(),
                "judge_tokens": result.get("total_tokens", 0)
            }
        except Exception:
            return {
                "score_normal": None,
                "score_compressed": None,
                "verdict": "Judge evaluation unavailable — could not parse the model's response.",
                "judge_tokens": 0
            }

    def run_compare(self, mode, question, subject=None):
        """Runs normal + compressed in parallel (two threads, since each is
        just blocking I/O against the Groq API), then asks the model to
        judge both answers. Used by the side-by-side compare UI."""
        if mode == "general":
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_normal = ex.submit(self.general_normal, question)
                f_compressed = ex.submit(self.general_compressed, question)
                normal_result = f_normal.result()
                compressed_result = f_compressed.result()
        elif mode == "rag":
            if not subject:
                raise ValueError("subject is required for RAG mode")
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_normal = ex.submit(self.rag_normal, question, subject)
                f_compressed = ex.submit(self.rag_compressed, question, subject)
                normal_result = f_normal.result()
                compressed_result = f_compressed.result()
        else:
            raise ValueError(f"Unknown mode: {mode}")

        comp_stats = compressed_result.get("compression_stats") or {}
        judge = self.judge_compare(
            question,
            normal_result.get("answer", ""),
            compressed_result.get("answer", ""),
            reduction=comp_stats.get("reduction"),
            original_tokens=comp_stats.get("original_tokens"),
            compressed_tokens=comp_stats.get("compressed_tokens"),
        )

        return {
            "mode": mode,
            "subject": subject if mode == "rag" else None,
            "question": question,
            "normal": normal_result,
            "compressed": compressed_result,
            "judge": judge,
        }
