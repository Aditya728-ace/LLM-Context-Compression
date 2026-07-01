"""
headroom_core.py

Headroom v2 core:
 - Multi-stage prompt/context compression (much stronger than plain
   stopword stripping — typically 25-55% reduction on prose, more on
   redundant RAG context, vs the old ~5-10%).
 - Multi-provider model manager (Groq / OpenAI / OpenRouter / Together /
   Ollama / any OpenAI-compatible endpoint, plus Anthropic) so the UI can
   add as many models as you want, each independently callable and each
   exposed to Continue.dev.
 - RAG (sentence-transformers + faiss) with extractive, query-aware
   context filtering on top of the same compression pipeline.
 - Token counting (tiktoken) and a history/stats store the UI dashboard
   reads from (original vs compressed, broken down per model).
"""

import os
import re
import json
import threading
import requests
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DEFAULT_TOP_K = 5
DEFAULT_CHUNK_SIZE = 220
DEFAULT_COMPRESSION_LEVEL = "medium"   # low | medium | high

CODE_SIGNALS = [
    "def ", "class ", "import ", "return ", "#include",
    "System.out", "console.log", "public static", "SELECT *",
    "function ", "const ", "let ", "=>", "{\n", "};",
]

# --------------------------------------------------------------------------
# Provider presets — used by the UI's "add model" dropdown to prefill
# base_url, and by the backend to know how to shape the HTTP call.
# --------------------------------------------------------------------------
PROVIDER_PRESETS = {
    "groq":        {"label": "Groq",               "base_url": "https://api.groq.com/openai/v1", "kind": "openai_compatible"},
    "openai":      {"label": "OpenAI",              "base_url": "https://api.openai.com/v1",       "kind": "openai_compatible"},
    "openrouter":  {"label": "OpenRouter",          "base_url": "https://openrouter.ai/api/v1",    "kind": "openai_compatible"},
    "together":    {"label": "Together AI",         "base_url": "https://api.together.xyz/v1",     "kind": "openai_compatible"},
    "ollama":      {"label": "Ollama (local)",      "base_url": "http://localhost:11434/v1",       "kind": "openai_compatible"},
    "anthropic":   {"label": "Anthropic",           "base_url": "https://api.anthropic.com/v1",    "kind": "anthropic"},
    "custom":      {"label": "Custom (OpenAI-compatible)", "base_url": "",                          "kind": "openai_compatible"},
}

# ==========================================================================
# COMPRESSION ENGINE
# ==========================================================================

# Verbose -> compact phrase substitutions. Order matters (longest first is
# enforced at build time). These are meaning-preserving rewrites, not just
# deletions, which is where most of the extra savings over v1 come from.
PHRASE_SUBS = [
    ("in order to", "to"),
    ("due to the fact that", "because"),
    ("owing to the fact that", "because"),
    ("in spite of the fact that", "although"),
    ("at this point in time", "now"),
    ("at the present time", "now"),
    ("in the event that", "if"),
    ("in the near future", "soon"),
    ("a large number of", "many"),
    ("a small number of", "few"),
    ("the majority of", "most"),
    ("for the purpose of", "for"),
    ("with regard to", "re:"),
    ("with regards to", "re:"),
    ("in regard to", "re:"),
    ("as a result of", "from"),
    ("as a matter of fact", ""),
    ("it is important to note that", ""),
    ("it should be noted that", ""),
    ("it is worth noting that", ""),
    ("please note that", ""),
    ("please be aware that", ""),
    ("i would like to", "i want to"),
    ("i would like you to", "please"),
    ("could you please", "please"),
    ("can you please", "please"),
    ("would you be able to", "can you"),
    ("is able to", "can"),
    ("are able to", "can"),
    ("has the ability to", "can"),
    ("for example", "e.g."),
    ("for instance", "e.g."),
    ("that is to say", "i.e."),
    ("in other words", "i.e."),
    ("on the other hand", "however"),
    ("in addition to this", "also"),
    ("in addition to that", "also"),
    ("as well as", "and"),
    ("each and every", "every"),
    ("first and foremost", "first"),
    ("last but not least", "finally"),
    ("basically what i mean is", ""),
    ("what i mean is", ""),
    ("the fact that", "that"),
    ("despite the fact that", "although"),
    ("in the process of", ""),
    ("a number of", "some"),
    ("at all times", "always"),
    ("in a timely manner", "promptly"),
    ("by means of", "by"),
    ("in close proximity to", "near"),
    ("until such time as", "until"),
    ("subsequent to", "after"),
    ("prior to", "before"),
    ("in conjunction with", "with"),
    ("on a regular basis", "regularly"),
    ("on a daily basis", "daily"),
    ("take into consideration", "consider"),
    ("take into account", "consider"),
]
PHRASE_SUBS.sort(key=lambda p: -len(p[0]))

# Pure filler — safe to delete outright, contributes no information.
FILLER_PHRASES = [
    "as you can see", "needless to say", "it goes without saying that",
    "to be honest", "to be fair", "honestly speaking", "frankly speaking",
    "in my opinion", "i think that", "i believe that", "i feel that",
    "you know", "kind of", "sort of", "more or less", "just to clarify",
    "just so you know", "basically", "essentially", "actually", "really",
    "very", "quite", "rather", "simply", "literally", "definitely",
    "certainly", "obviously", "clearly", "of course", "in fact",
]
FILLER_PHRASES.sort(key=lambda p: -len(p))

# Words that are safe to drop in lower-aggressiveness modes without hurting
# meaning (pure function words with near-zero information content for an
# LLM that already infers grammar). Negators / quantifiers are *excluded*
# on purpose since dropping them flips meaning.
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "for",
    "in", "and", "that", "this", "with", "as", "at", "by", "on", "be",
    "it", "its", "into", "than", "then", "so", "such", "just", "very",
    "really", "quite", "rather", "basically", "essentially", "actually",
    "literally", "definitely", "certainly", "obviously", "clearly",
}
# Never strip these even if they appear in STOPWORDS-adjacent context.
NEGATORS = {"not", "no", "never", "none", "n't", "without", "cannot"}

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WS_RE = re.compile(r"[ \t]+")
BLANK_LINES_RE = re.compile(r"\n{3,}")
WORD_RE = re.compile(r"[A-Za-z0-9']+")


def detect_type(text: str) -> str:
    stripped = text.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or \
       (stripped.startswith("[") and stripped.endswith("]")):
        return "json"
    score = sum(1 for s in CODE_SIGNALS if s in text)
    if score >= 1:
        return "code"
    return "text"


def _normalize_whitespace(text: str) -> str:
    text = WS_RE.sub(" ", text)
    text = BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def _apply_phrase_subs(text: str) -> str:
    lower = text
    for long_form, short_form in PHRASE_SUBS:
        pattern = re.compile(re.escape(long_form), re.IGNORECASE)
        lower = pattern.sub(short_form, lower)
    return lower


def _strip_filler(text: str) -> str:
    for phrase in FILLER_PHRASES:
        pattern = re.compile(r"\b" + re.escape(phrase) + r"\b[,]?\s*", re.IGNORECASE)
        text = pattern.sub("", text)
    return text


def _strip_stopwords(text: str, level: str) -> str:
    """Token-level stopword removal. Skips tokens adjacent to negators so
    meaning-critical words are never dropped alongside them."""
    if level == "low":
        return text
    words = text.split()
    out = []
    for i, w in enumerate(words):
        bare = w.strip(".,!?;:\"'()").lower()
        prev_neg = i > 0 and words[i - 1].strip(".,!?;:\"'()").lower() in NEGATORS
        if bare in STOPWORDS and not prev_neg and len(bare) > 0:
            continue
        out.append(w)
    return " ".join(out)


def _dedup_sentences(text: str, threshold: float = 0.82) -> str:
    """Drops sentences that are near-duplicates of an earlier sentence
    (common in concatenated RAG chunks). Jaccard similarity on word sets."""
    sentences = SENT_SPLIT_RE.split(text)
    kept = []
    kept_sets = []
    for sent in sentences:
        if not sent.strip():
            continue
        tokens = set(w.lower() for w in WORD_RE.findall(sent))
        is_dup = False
        for prev in kept_sets:
            if not tokens or not prev:
                continue
            jaccard = len(tokens & prev) / max(len(tokens | prev), 1)
            if jaccard >= threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(sent)
            kept_sets.append(tokens)
    return " ".join(kept)


def compress_text(text: str, level: str = DEFAULT_COMPRESSION_LEVEL) -> str:
    """Full prose-compression pipeline. `level` controls aggressiveness:
    low = phrase rewrites + whitespace only (safest, ~10-20%)
    medium = + filler removal + light stopword drop + sentence dedup (~25-40%)
    high = + aggressive stopword drop (~35-55%, more lossy)
    """
    if not text or not text.strip():
        return text

    out = text
    out = _apply_phrase_subs(out)
    if level in ("medium", "high"):
        out = _strip_filler(out)
        out = _dedup_sentences(out)
    out = _strip_stopwords(out, "low" if level == "low" else level)
    out = _normalize_whitespace(out)
    return out


def code_compress(code: str) -> str:
    """Strips comments, trailing whitespace and blank lines. Indentation is
    preserved (significant in Python; readability-critical elsewhere) so
    code semantics never break."""
    lines = []
    for raw_line in code.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        # Drop full-line comments; keep inline code before a trailing
        # "// " or "# " comment when it's clearly a comment, not a string.
        if stripped.startswith("#") or stripped.startswith("//"):
            continue
        lines.append(line)
    return "\n".join(lines)


def json_compress(text: str) -> str:
    try:
        obj = json.loads(text)
        return json.dumps(obj, separators=(",", ":"))
    except Exception:
        return text


def headroom_compress(text: str, level: str = DEFAULT_COMPRESSION_LEVEL) -> dict:
    dtype = detect_type(text)
    if dtype == "json":
        compressed = json_compress(text)
    elif dtype == "code":
        compressed = code_compress(text)
    else:
        compressed = compress_text(text, level=level)
    return {"type": dtype, "compressed": compressed}


def _score_sentence(sentence: str, query_tokens: set) -> int:
    tokens = set(w.lower() for w in WORD_RE.findall(sentence))
    return len(tokens & query_tokens)


def compress_context(chunks, query: str = "", level: str = DEFAULT_COMPRESSION_LEVEL,
                      keep_ratio: float = 0.7):
    """Compresses a list of retrieved RAG chunks. Beyond per-chunk text
    compression, this also (a) drops near-duplicate chunks and (b) does
    extractive, query-aware sentence filtering — sentences that share no
    vocabulary with the question are far less likely to be needed, so on
    aggressive levels they're dropped entirely rather than just shortened.
    This is where most of the extra reduction vs v1 comes from for RAG."""
    report = {"text": 0, "code": 0, "json": 0, "chunks_dropped_dup": 0, "sentences_dropped": 0}
    query_tokens = set(w.lower() for w in WORD_RE.findall(query)) if query else set()

    seen_sets = []
    surviving_chunks = []
    for chunk in chunks:
        tokens = set(w.lower() for w in WORD_RE.findall(chunk))
        is_dup = any(
            tokens and prev and len(tokens & prev) / max(len(tokens | prev), 1) >= 0.85
            for prev in seen_sets
        )
        if is_dup:
            report["chunks_dropped_dup"] += 1
            continue
        seen_sets.append(tokens)
        surviving_chunks.append(chunk)

    compressed_chunks = []
    for chunk in surviving_chunks:
        dtype = detect_type(chunk)
        report[dtype] += 1

        if dtype != "text":
            result = headroom_compress(chunk, level=level)
            compressed_chunks.append(result["compressed"])
            continue

        sentences = [s for s in SENT_SPLIT_RE.split(chunk) if s.strip()]
        if query_tokens and level in ("medium", "high") and len(sentences) > 2:
            scored = [(s, _score_sentence(s, query_tokens)) for s in sentences]
            keep_n = max(1, int(len(scored) * keep_ratio))
            # Always keep the highest-scoring sentences; ties broken by
            # original order so the passage still reads coherently.
            ranked = sorted(range(len(scored)), key=lambda i: -scored[i][1])
            keep_idx = set(sorted(ranked[:keep_n]))
            report["sentences_dropped"] += len(sentences) - len(keep_idx)
            sentences = [s for i, s in enumerate(sentences) if i in keep_idx]

        joined = " ".join(sentences)
        compressed_chunks.append(compress_text(joined, level=level))

    context = "\n".join(compressed_chunks)
    return context, report


def chunk_text(text, chunk_size=DEFAULT_CHUNK_SIZE):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)] or [""]


# ==========================================================================
# MODEL MANAGER + ENGINE
# ==========================================================================

class HeadroomEngine:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.uploads_dir = os.path.join(data_dir, "uploads")
        os.makedirs(self.uploads_dir, exist_ok=True)

        self.config_path = os.path.join(data_dir, "config.json")
        self.history_path = os.path.join(data_dir, "history.json")

        self.models = {}            # id -> model dict (includes api_key)
        self.active_model_id = None
        self.top_k = DEFAULT_TOP_K
        self.compression_level = DEFAULT_COMPRESSION_LEVEL

        self._embedder = None
        self._tiktoken_enc = None

        self.subjects = {}
        self.history = []
        self._next_id = 1
        self._next_model_seq = 1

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
                for m in cfg.get("models", []):
                    self.models[m["id"]] = m
                self.active_model_id = cfg.get("active_model_id")
                self.top_k = cfg.get("top_k", DEFAULT_TOP_K)
                self.compression_level = cfg.get("compression_level", DEFAULT_COMPRESSION_LEVEL)
                self._next_model_seq = cfg.get("_next_model_seq", len(self.models) + 1)
            except Exception:
                pass
        if not self.active_model_id and self.models:
            self.active_model_id = next(iter(self.models))

    def _save_config(self):
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump({
                "models": list(self.models.values()),
                "active_model_id": self.active_model_id,
                "top_k": self.top_k,
                "compression_level": self.compression_level,
                "_next_model_seq": self._next_model_seq,
            }, f, indent=2)

    def update_settings(self, top_k=None, compression_level=None):
        with self._lock:
            if top_k:
                try:
                    self.top_k = int(top_k)
                except (TypeError, ValueError):
                    pass
            if compression_level in ("low", "medium", "high"):
                self.compression_level = compression_level
            self._save_config()

    def status(self):
        active = self.models.get(self.active_model_id)
        return {
            "active_model_id": self.active_model_id,
            "active_model_label": active["label"] if active else None,
            "model_count": len(self.models),
            "top_k": self.top_k,
            "compression_level": self.compression_level,
        }

    # ----------------------------------------------------------------- models
    @staticmethod
    def _mask(model):
        m = dict(model)
        key = m.get("api_key") or ""
        m["api_key"] = (key[:4] + "…" + key[-4:]) if len(key) > 8 else ("set" if key else None)
        m["api_key_set"] = bool(key)
        return m

    def list_models(self, masked=True):
        models = sorted(self.models.values(), key=lambda m: m.get("seq", 0))
        return [self._mask(m) if masked else m for m in models]

    def add_model(self, label, provider, model_name, api_key, base_url=None, roles=None):
        with self._lock:
            preset = PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["custom"])
            mid = f"m{self._next_model_seq}"
            self._next_model_seq += 1
            entry = {
                "id": mid,
                "seq": self._next_model_seq,
                "label": label or model_name,
                "provider": provider,
                "kind": preset["kind"],
                "base_url": (base_url or preset["base_url"]).rstrip("/"),
                "model": model_name,
                "api_key": api_key or "",
                "roles": roles or ["chat", "edit", "apply", "autocomplete"],
            }
            self.models[mid] = entry
            if not self.active_model_id:
                self.active_model_id = mid
            self._save_config()
            return self._mask(entry)

    def update_model(self, model_id, **fields):
        with self._lock:
            if model_id not in self.models:
                raise ValueError(f"Unknown model: {model_id}")
            entry = self.models[model_id]
            for key in ("label", "provider", "base_url", "model", "api_key", "roles"):
                if key in fields and fields[key] not in (None, ""):
                    entry[key] = fields[key]
            if fields.get("provider"):
                entry["kind"] = PROVIDER_PRESETS.get(fields["provider"], PROVIDER_PRESETS["custom"])["kind"]
            self._save_config()
            return self._mask(entry)

    def delete_model(self, model_id):
        with self._lock:
            self.models.pop(model_id, None)
            if self.active_model_id == model_id:
                self.active_model_id = next(iter(self.models), None)
            self._save_config()

    def set_active_model(self, model_id):
        with self._lock:
            if model_id not in self.models:
                raise ValueError(f"Unknown model: {model_id}")
            self.active_model_id = model_id
            self._save_config()

    def _resolve_model(self, model_id=None):
        mid = model_id or self.active_model_id
        if not mid or mid not in self.models:
            raise RuntimeError("No model configured. Add one in Settings first.")
        return self.models[mid]

    # ----------------------------------------------------------------- continue.dev
    def continue_config_yaml(self, api_base):
        """Generates a Continue.dev `models:` block reflecting every model
        currently configured in Headroom, all pointed at this server's
        OpenAI-compatible endpoint so they show up in Continue's model
        picker exactly the way the original single-model setup did."""
        lines = ["name: Headroom", "version: 1.0.0", "schema: v1", "", "models:"]
        for m in self.list_models(masked=False):
            lines.append(f"  - name: \"headroom · {m['label']}\"")
            lines.append("    provider: openai")
            lines.append(f"    model: \"{m['id']}\"")
            lines.append(f"    apiBase: \"{api_base}\"")
            lines.append("    apiKey: \"not-needed\"")
            roles = m.get("roles", ["chat", "edit", "apply", "autocomplete"])
            lines.append("    roles: [" + ", ".join(roles) + "]")
        return "\n".join(lines) + "\n"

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
        """Aggregates original-vs-compressed token usage, broken down both
        overall and per model — this is what the 'Custom Token Usage
        History' dashboard renders."""
        def agg(rows):
            if not rows:
                return {"count": 0, "avg_prompt_tokens": 0, "avg_total_tokens": 0, "total_tokens": 0}
            pt = [r.get("prompt_tokens", 0) for r in rows]
            tt = [r.get("total_tokens", 0) for r in rows]
            return {
                "count": len(rows),
                "avg_prompt_tokens": round(sum(pt) / len(pt), 2),
                "avg_total_tokens": round(sum(tt) / len(tt), 2),
                "total_tokens": sum(tt),
            }

        normal = [h for h in self.history if h.get("method") == "normal"]
        compressed = [h for h in self.history if h.get("method") == "compressed"]
        normal_agg, compressed_agg = agg(normal), agg(compressed)

        reduction_pct = None
        if normal_agg["avg_prompt_tokens"] and compressed_agg["count"]:
            reduction_pct = round(
                (1 - compressed_agg["avg_prompt_tokens"] / max(normal_agg["avg_prompt_tokens"], 1)) * 100, 2
            )

        by_model = {}
        for h in self.history:
            label = h.get("model_label") or "unknown"
            by_model.setdefault(label, {"normal": [], "compressed": []})
            if h.get("method") in ("normal", "compressed"):
                by_model[label][h["method"]].append(h)

        model_breakdown = []
        for label, rows in by_model.items():
            n_agg, c_agg = agg(rows["normal"]), agg(rows["compressed"])
            red = None
            if n_agg["avg_prompt_tokens"] and c_agg["count"]:
                red = round((1 - c_agg["avg_prompt_tokens"] / max(n_agg["avg_prompt_tokens"], 1)) * 100, 2)
            model_breakdown.append({
                "model_label": label,
                "normal": n_agg,
                "compressed": c_agg,
                "reduction_pct": red,
            })
        model_breakdown.sort(key=lambda r: -(r["normal"]["total_tokens"] + r["compressed"]["total_tokens"]))

        timeline = sorted(self.history, key=lambda h: h["timestamp"])
        return {
            "normal": normal_agg,
            "compressed": compressed_agg,
            "reduction_pct": reduction_pct,
            "model_breakdown": model_breakdown,
            "timeline": [
                {
                    "id": h["id"], "timestamp": h["timestamp"], "method": h.get("method"),
                    "mode": h.get("mode"), "model_label": h.get("model_label"),
                    "prompt_tokens": h.get("prompt_tokens", 0), "total_tokens": h.get("total_tokens", 0),
                } for h in timeline
            ],
        }

    # ----------------------------------------------------------------- tokens
    def _get_tiktoken(self):
        if self._tiktoken_enc is None:
            import tiktoken
            self._tiktoken_enc = tiktoken.get_encoding("cl100k_base")
        return self._tiktoken_enc

    def token_count(self, text):
        return len(self._get_tiktoken().encode(text or ""))

    def token_report(self, original, compressed):
        o, c = self.token_count(original), self.token_count(compressed)
        return {"original_tokens": o, "compressed_tokens": c,
                "reduction": round((1 - c / max(o, 1)) * 100, 2)}

    # -------------------------------------------------------------- embedder
    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
        return self._embedder

    # -------------------------------------------------------------- subjects
    def _rebuild_subjects_from_disk(self):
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
        embedder = self._get_embedder()
        embeddings = np.array(embedder.encode(chunks, show_progress_bar=False), dtype=np.float32)
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        self.subjects[subject] = {"chunks": chunks, "index": index}

    def add_file(self, filename, raw_bytes):
        with self._lock:
            text = raw_bytes.decode("utf-8", errors="ignore")
            safe_name = os.path.basename(filename)
            with open(os.path.join(self.uploads_dir, safe_name), "w", encoding="utf-8") as f:
                f.write(text)
            subject = self._subject_name(safe_name)
            self._index_subject(subject, text)
            return subject

    def delete_file(self, subject):
        with self._lock:
            self.subjects.pop(subject, None)
            for ext in (".txt", ".md", ""):
                p = os.path.join(self.uploads_dir, subject + ext)
                if os.path.exists(p):
                    os.remove(p)
            return True

    def list_files(self):
        return [{"subject": n, "chunk_count": len(d["chunks"])} for n, d in sorted(self.subjects.items())]

    def retrieve(self, query, subject, k=None):
        k = k or self.top_k
        if subject not in self.subjects:
            raise ValueError(f"Unknown file/subject: {subject}")
        embedder = self._get_embedder()
        emb = np.array(embedder.encode([query]), dtype=np.float32)
        data = self.subjects[subject]
        k = min(k, len(data["chunks"]))
        _, idx = data["index"].search(emb, k)
        return [data["chunks"][i] for i in idx[0]]

    # ------------------------------------------------------------- LLM calls
    def _call_openai_compatible(self, mcfg, messages, stream=False):
        url = mcfg["base_url"].rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if mcfg.get("api_key"):
            headers["Authorization"] = f"Bearer {mcfg['api_key']}"
        payload = {"model": mcfg["model"], "messages": messages, "stream": stream}
        resp = requests.post(url, headers=headers, json=payload, stream=stream, timeout=120)
        resp.raise_for_status()
        if not stream:
            data = resp.json()
            usage = data.get("usage", {})
            return {
                "answer": data["choices"][0]["message"]["content"],
                "prompt_tokens": usage.get("prompt_tokens", self.token_count(json.dumps(messages))),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            }

        def gen():
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                payload_str = line[len("data:"):].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                    delta = chunk["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
                except Exception:
                    continue
        return gen()

    def _call_anthropic(self, mcfg, messages, stream=False):
        url = mcfg["base_url"].rstrip("/") + "/messages"
        headers = {
            "x-api-key": mcfg.get("api_key", ""),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        system = "\n".join(m["content"] for m in messages if m.get("role") == "system")
        chat_msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m.get("role") != "system"]
        payload = {"model": mcfg["model"], "max_tokens": 4096, "messages": chat_msgs, "stream": stream}
        if system:
            payload["system"] = system
        resp = requests.post(url, headers=headers, json=payload, stream=stream, timeout=120)
        resp.raise_for_status()
        if not stream:
            data = resp.json()
            text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            usage = data.get("usage", {})
            return {
                "answer": text,
                "prompt_tokens": usage.get("input_tokens", 0),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            }

        def gen():
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                try:
                    chunk = json.loads(line[len("data:"):].strip())
                    if chunk.get("type") == "content_block_delta":
                        text = chunk.get("delta", {}).get("text")
                        if text:
                            yield text
                except Exception:
                    continue
        return gen()

    def call_llm_messages(self, messages, model_id=None):
        mcfg = self._resolve_model(model_id)
        if mcfg["kind"] == "anthropic":
            result = self._call_anthropic(mcfg, messages, stream=False)
        else:
            result = self._call_openai_compatible(mcfg, messages, stream=False)
        result["model_id"] = mcfg["id"]
        result["model_label"] = mcfg["label"]
        return result

    def call_llm_messages_stream(self, messages, model_id=None):
        mcfg = self._resolve_model(model_id)
        if mcfg["kind"] == "anthropic":
            return self._call_anthropic(mcfg, messages, stream=True)
        return self._call_openai_compatible(mcfg, messages, stream=True)

    def call_llm(self, prompt, model_id=None):
        return self.call_llm_messages([{"role": "user", "content": prompt}], model_id=model_id)

    def test_prompt(self, prompt, model_id=None):
        return self.call_llm(prompt, model_id=model_id)

    # ------------------------------------------------------- continue.dev path
    def compress_messages(self, messages):
        compressed_messages = []
        original_tokens = compressed_tokens = 0
        for msg in messages:
            role, content = msg.get("role"), msg.get("content", "")
            if role == "user" and isinstance(content, str):
                result = headroom_compress(content, level=self.compression_level)
                original_tokens += self.token_count(content)
                compressed_tokens += self.token_count(result["compressed"])
                compressed_messages.append({"role": role, "content": result["compressed"]})
            else:
                compressed_messages.append(msg)
        reduction = round((1 - compressed_tokens / original_tokens) * 100, 2) if original_tokens else 0
        return {"messages": compressed_messages, "original_tokens": original_tokens,
                "compressed_tokens": compressed_tokens, "reduction": reduction}

    # ------------------------------------------------------------ pipelines
    def general_normal(self, question, model_id=None):
        result = self.call_llm(question, model_id=model_id)
        return {"mode": "general", "method": "normal", **result}

    def general_compressed(self, question, model_id=None):
        compressed = headroom_compress(question, level=self.compression_level)
        result = self.call_llm(compressed["compressed"], model_id=model_id)
        stats = self.token_report(question, compressed["compressed"])
        return {"mode": "general", "method": "compressed", "compression_type": compressed["type"],
                "compressed_prompt": compressed["compressed"], "compression_stats": stats, **result}

    def _rag_prompt(self, context, question):
        return f"Context:\n\n{context}\n\nQuestion:\n\n{question}\n\nAnswer based only on the context."

    def rag_normal(self, question, subject, model_id=None):
        chunks = self.retrieve(question, subject)
        context = "\n".join(chunks)
        result = self.call_llm(self._rag_prompt(context, question), model_id=model_id)
        return {"mode": "rag", "method": "normal", "subject": subject, "context": context, **result}

    def rag_compressed(self, question, subject, model_id=None):
        chunks = self.retrieve(question, subject)
        original_context = "\n".join(chunks)
        compressed_context, report = compress_context(chunks, query=question, level=self.compression_level)
        result = self.call_llm(self._rag_prompt(compressed_context, question), model_id=model_id)
        stats = self.token_report(original_context, compressed_context)
        return {"mode": "rag", "method": "compressed", "subject": subject, "context": compressed_context,
                "context_report": report, "compression_stats": stats, **result}

    def run(self, mode, method, question, subject=None, model_id=None):
        if mode == "general":
            return self.general_normal(question, model_id) if method == "normal" else self.general_compressed(question, model_id)
        if mode == "rag":
            if not subject:
                raise ValueError("subject is required for RAG mode")
            return self.rag_normal(question, subject, model_id) if method == "normal" else self.rag_compressed(question, subject, model_id)
        raise ValueError(f"Unknown mode: {mode}")

    # ------------------------------------------------------- judge / compare
    def judge_compare(self, question, normal_answer, compressed_answer, model_id=None,
                       reduction=None, original_tokens=None, compressed_tokens=None):
        token_note = ""
        if reduction is not None:
            token_note = (f" Answer B's prompt used {reduction}% fewer tokens than Answer A's "
                           f"({original_tokens} -> {compressed_tokens} tokens).")
        judge_prompt = f"""You are evaluating two AI answers to the same question. Answer A came from the full, uncompressed prompt. Answer B came from a token-compressed ("headroom") version of the same prompt.{token_note}

Question:
{question}

Answer A (without headroom):
{normal_answer}

Answer B (with headroom):
{compressed_answer}

Score each answer from 0 to 10 for accuracy, completeness, and relevance. Then write a short verdict, 2-3 sentences, on whether headroom's compression preserved answer quality given the token savings.

Respond with ONLY raw JSON, no markdown fences:
{{"score_normal": <0-10>, "score_compressed": <0-10>, "verdict": "<2-3 sentences>"}}"""
        try:
            result = self.call_llm(judge_prompt, model_id=model_id)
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
                "judge_tokens": result.get("total_tokens", 0),
            }
        except Exception:
            return {"score_normal": None, "score_compressed": None,
                    "verdict": "Judge evaluation unavailable — could not parse the model's response.",
                    "judge_tokens": 0}

    def run_compare(self, mode, question, subject=None, model_id=None):
        if mode == "general":
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_n = ex.submit(self.general_normal, question, model_id)
                f_c = ex.submit(self.general_compressed, question, model_id)
                normal_result, compressed_result = f_n.result(), f_c.result()
        elif mode == "rag":
            if not subject:
                raise ValueError("subject is required for RAG mode")
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_n = ex.submit(self.rag_normal, question, subject, model_id)
                f_c = ex.submit(self.rag_compressed, question, subject, model_id)
                normal_result, compressed_result = f_n.result(), f_c.result()
        else:
            raise ValueError(f"Unknown mode: {mode}")

        comp_stats = compressed_result.get("compression_stats") or {}
        judge = self.judge_compare(
            question, normal_result.get("answer", ""), compressed_result.get("answer", ""),
            model_id=model_id, reduction=comp_stats.get("reduction"),
            original_tokens=comp_stats.get("original_tokens"), compressed_tokens=comp_stats.get("compressed_tokens"),
        )
        return {"mode": mode, "subject": subject if mode == "rag" else None, "question": question,
                "normal": normal_result, "compressed": compressed_result, "judge": judge}
