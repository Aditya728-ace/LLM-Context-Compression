import os
import json
import time
import uuid
import traceback

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from flask import Flask, request, jsonify, render_template, Response, stream_with_context
from headroom_core import HeadroomEngine, PROVIDER_PRESETS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

engine = HeadroomEngine(DATA_DIR)


def error_response(message, status=400):
    return jsonify({"ok": False, "error": message}), status


@app.route("/")
def index():
    return render_template("index.html")


# --------------------------------------------------------------------- meta
@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({"ok": True, **engine.status()})


@app.route("/api/providers", methods=["GET"])
def providers():
    return jsonify({"ok": True, "providers": {k: {"label": v["label"], "base_url": v["base_url"], "kind": v["kind"]}
                                               for k, v in PROVIDER_PRESETS.items()}})


@app.route("/api/settings", methods=["POST"])
def settings():
    body = request.get_json(force=True) or {}
    engine.update_settings(compression_level=body.get("compression_level"))
    return jsonify({"ok": True, **engine.status()})


# -------------------------------------------------------------------- models
@app.route("/api/models", methods=["GET"])
def list_models():
    return jsonify({"ok": True, "models": engine.list_models(), "active_model_id": engine.active_model_id})


@app.route("/api/models", methods=["POST"])
def add_model():
    body = request.get_json(force=True) or {}
    if not body.get("model"):
        return error_response("Model name/id is required (e.g. 'openai/gpt-oss-20b').")
    try:
        entry = engine.add_model(
            label=body.get("label"), provider=body.get("provider", "custom"),
            model_name=body["model"], api_key=body.get("api_key"),
            base_url=body.get("base_url"), roles=body.get("roles"),
        )
        return jsonify({"ok": True, "model": entry, "models": engine.list_models()})
    except Exception as e:
        traceback.print_exc()
        return error_response(str(e), 500)


@app.route("/api/models/<model_id>", methods=["PUT"])
def update_model(model_id):
    body = request.get_json(force=True) or {}
    try:
        entry = engine.update_model(model_id, **body)
        return jsonify({"ok": True, "model": entry, "models": engine.list_models()})
    except Exception as e:
        return error_response(str(e), 500)


@app.route("/api/models/<model_id>", methods=["DELETE"])
def delete_model(model_id):
    engine.delete_model(model_id)
    return jsonify({"ok": True, "models": engine.list_models(), "active_model_id": engine.active_model_id})


@app.route("/api/models/<model_id>/activate", methods=["POST"])
def activate_model(model_id):
    try:
        engine.set_active_model(model_id)
        return jsonify({"ok": True, **engine.status()})
    except Exception as e:
        return error_response(str(e), 500)


@app.route("/api/models/<model_id>/test", methods=["POST"])
def test_model(model_id):
    body = request.get_json(force=True) or {}
    prompt = (body.get("prompt") or "Say hello in five words or fewer.").strip()
    try:
        result = engine.test_prompt(prompt, model_id=model_id)
        return jsonify({"ok": True, **result})
    except Exception as e:
        traceback.print_exc()
        return error_response(str(e), 500)


@app.route("/api/continue-config", methods=["GET"])
def continue_config():
    api_base = request.host_url.rstrip("/") + "/v1"
    return jsonify({"ok": True, "yaml": engine.continue_config_yaml(api_base), "api_base": api_base})


# ---------------------------------------------------------------------- history
@app.route("/api/history", methods=["GET"])
def get_history():
    return jsonify({"ok": True, "history": list(reversed(engine.history))})


@app.route("/api/history/<int:record_id>", methods=["DELETE"])
def delete_history_item(record_id):
    engine.delete_history(record_id)
    return jsonify({"ok": True, "stats": engine.get_stats()})


@app.route("/api/history", methods=["DELETE"])
def clear_history():
    engine.clear_history()
    return jsonify({"ok": True, "stats": engine.get_stats()})


@app.route("/api/stats", methods=["GET"])
def stats():
    return jsonify({"ok": True, "stats": engine.get_stats()})


# ============================================================
# OpenAI-compatible endpoints — this is what Continue.dev (and
# Copilot/Augment-style "openai provider" clients) talk to. Every model
# added in the UI shows up here under its own id, so it shows up as its
# own entry in Continue's model picker (see /api/continue-config for the
# matching config.yaml block).
# ============================================================
@app.route("/v1/models", methods=["GET"])
def v1_models():
    return jsonify({
        "object": "list",
        "data": [{"id": m["id"], "object": "model", "owned_by": "headroom",
                   "headroom_label": m["label"]} for m in engine.list_models()],
    })


@app.route("/v1/chat/completions", methods=["POST"])
def v1_chat_completions():
    body = request.get_json(force=True) or {}
    messages = body.get("messages", [])
    requested_model = body.get("model")
    model_id = requested_model if requested_model in engine.models else None
    stream_requested = bool(body.get("stream", False))

    # Every user-role message is run through headroom compression before
    # it reaches the model — the actual token-saving step for Continue.dev
    # traffic, since Continue/Copilot/Augment don't expose a hook into
    # their own request pipeline.
    compression = engine.compress_messages(messages)
    compressed_messages = compression["messages"]

    last_user_msg = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
    try:
        mcfg = engine._resolve_model(model_id)
    except Exception as e:
        return error_response(str(e), 400)

    def log_history(answer_text, prompt_tokens, completion_tokens):
        try:
            engine.add_history({
                "mode": "continue", "method": "compressed", "subject": None,
                "question": last_user_msg, "answer": answer_text,
                "model_id": mcfg["id"], "model_label": mcfg["label"],
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "compression_stats": {
                    "original_tokens": compression["original_tokens"],
                    "compressed_tokens": compression["compressed_tokens"],
                    "reduction": compression["reduction"],
                },
            })
        except Exception:
            traceback.print_exc()

    if not stream_requested:
        try:
            result = engine.call_llm_messages(compressed_messages, model_id=mcfg["id"])
        except Exception as e:
            traceback.print_exc()
            return error_response(str(e), 500)
        log_history(result.get("answer", ""), result.get("prompt_tokens", 0), result.get("completion_tokens", 0))
        return jsonify({
            "id": f"chatcmpl-{uuid.uuid4()}", "object": "chat.completion", "created": int(time.time()),
            "model": mcfg["id"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result["answer"]}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                      "total_tokens": result["total_tokens"]},
        })

    completion_id = f"chatcmpl-{uuid.uuid4()}"
    created_ts = int(time.time())

    def sse_chunk(delta_content=None, finish_reason=None):
        payload = {
            "id": completion_id, "object": "chat.completion.chunk", "created": created_ts, "model": mcfg["id"],
            "choices": [{"index": 0, "delta": ({"content": delta_content} if delta_content is not None else {}),
                         "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    def generate():
        full_answer = []
        try:
            for delta in engine.call_llm_messages_stream(compressed_messages, model_id=mcfg["id"]):
                full_answer.append(delta)
                yield sse_chunk(delta_content=delta)
        except Exception:
            traceback.print_exc()
        finally:
            yield sse_chunk(finish_reason="stop")
            yield "data: [DONE]\n\n"
            answer_text = "".join(full_answer)
            completion_tokens = engine.token_count(answer_text)
            log_history(answer_text, compression["compressed_tokens"], completion_tokens)

    return Response(stream_with_context(generate()), mimetype="text/event-stream")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
