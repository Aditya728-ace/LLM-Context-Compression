import os
import traceback
import json
from datetime import datetime

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from flask import Flask, request, jsonify, render_template
from headroom_core import HeadroomEngine, headroom_compress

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

@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({"ok": True, **engine.status()})

@app.route("/api/settings", methods=["POST"])
def settings():
    body = request.get_json(force=True) or {}
    engine.update_settings(
        api_key=body.get("api_key"),
        model=body.get("model"),
        top_k=body.get("top_k")
    )
    return jsonify({"ok": True, **engine.status()})

@app.route("/api/test", methods=["POST"])
def test_api():
    body = request.get_json(force=True) or {}
    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        return error_response("Enter a prompt to test.")
    if not engine.api_key:
        return error_response("No API key set. Add one above first.")
    try:
        result = engine.test_prompt(prompt, model=body.get("model"))
        return jsonify({"ok": True, **result})
    except Exception as e:
        traceback.print_exc()
        return error_response(str(e), 500)

@app.route("/api/files", methods=["GET"])
def list_files():
    return jsonify({"ok": True, "files": engine.list_files()})

@app.route("/api/files", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return error_response("No file part in request.")
    f = request.files["file"]
    if not f.filename:
        return error_response("No file selected.")
    if not f.filename.lower().endswith((".txt", ".md")):
        return error_response("Only .txt or .md files are supported right now.")
    try:
        raw = f.read()
        subject = engine.add_file(f.filename, raw)
        return jsonify({"ok": True, "subject": subject, "files": engine.list_files()})
    except Exception as e:
        traceback.print_exc()
        return error_response(f"Failed to process file: {e}", 500)

@app.route("/api/files/<subject>", methods=["DELETE"])
def delete_file(subject):
    engine.delete_file(subject)
    return jsonify({"ok": True, "files": engine.list_files()})

@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json(force=True) or {}
    mode = body.get("mode")
    method = body.get("method")
    question = (body.get("question") or "").strip()
    subject = body.get("subject")

    if mode not in ("general", "rag"):
        return error_response("mode must be 'general' or 'rag'.")
    if method not in ("normal", "compressed"):
        return error_response("method must be 'normal' or 'compressed'.")
    if not question:
        return error_response("Enter a prompt first.")
    if mode == "rag" and not subject:
        return error_response("Please select a file.")
    if not engine.api_key:
        return error_response("No API key set. Add one in Settings first.")

    try:
        result = engine.run(mode, method, question, subject=subject)
    except Exception as e:
        traceback.print_exc()
        return error_response(str(e), 500)

    record = {
        "mode": mode,
        "method": method,
        "subject": subject if mode == "rag" else None,
        "question": question,
        "answer": result.get("answer"),
        "prompt_tokens": result.get("prompt_tokens", 0),
        "completion_tokens": result.get("completion_tokens", 0),
        "total_tokens": result.get("total_tokens", 0),
        "compression_stats": result.get("compression_stats"),
        "context_report": result.get("context_report"),
    }
    saved = engine.add_history(record)

    return jsonify({"ok": True, "result": result, "history_entry": saved})

@app.route("/api/compare", methods=["POST"])
def compare():
    body = request.get_json(force=True) or {}
    mode = body.get("mode")
    question = (body.get("question") or "").strip()
    subject = body.get("subject")

    if mode not in ("general", "rag"):
        return error_response("mode must be 'general' or 'rag'.")
    if not question:
        return error_response("Enter a prompt first.")
    if mode == "rag" and not subject:
        return error_response("Please select a file.")
    if not engine.api_key:
        return error_response("No API key set. Add one in Settings first.")

    try:
        result = engine.run_compare(mode, question, subject=subject)
    except Exception as e:
        traceback.print_exc()
        return error_response(str(e), 500)

    normal_result = result["normal"]
    compressed_result = result["compressed"]
    judge = result["judge"]

    def make_record(side_result, method, judge_score):
        return {
            "mode": mode,
            "method": method,
            "subject": subject if mode == "rag" else None,
            "question": question,
            "answer": side_result.get("answer"),
            "prompt_tokens": side_result.get("prompt_tokens", 0),
            "completion_tokens": side_result.get("completion_tokens", 0),
            "total_tokens": side_result.get("total_tokens", 0),
            "compression_stats": side_result.get("compression_stats"),
            "context_report": side_result.get("context_report"),
            "judge_score": judge_score,
        }

    saved_normal = engine.add_history(make_record(normal_result, "normal", judge.get("score_normal")))
    saved_compressed = engine.add_history(make_record(compressed_result, "compressed", judge.get("score_compressed")))

    return jsonify({
        "ok": True,
        "result": result,
        "history_entries": [saved_normal, saved_compressed]
    })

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

# OpenAI-compatible endpoint for Continue.dev
@app.route("/v1/models", methods=["GET"])
def list_models():
    return jsonify({
        "object": "list",
        "data": [
            {"id": "openai/gpt-oss-120b", "object": "model", "owned_by": "headroom"}
        ]
    })

@app.route("/v1/chat/completions", methods=["POST"])
def openai_compatible():
    body = request.get_json(force=True) or {}
    messages = body.get("messages", [])
    
    user_message = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            user_message = msg.get("content", "")
            break

    if not user_message:
        return error_response("No user message found.", 400)

    if not engine.api_key:
        return error_response("No API key set.", 401)

    try:
        # Compress the prompt
        compressed = headroom_compress(user_message)
        compressed_text = compressed["compressed"]
        compression_type = compressed["type"]

        # Call Groq with compressed prompt
        result = engine.call_llm(compressed_text)

        # Log to history
        engine.add_history({
            "mode": "general",
            "method": "compressed",
            "question": user_message,
            "answer": result.get("answer"),
            "prompt_tokens": result.get("prompt_tokens", 0),
            "completion_tokens": result.get("completion_tokens", 0),
            "total_tokens": result.get("total_tokens", 0),
            "compression_stats": engine.token_report(user_message, compressed_text),
            "compression_type": compression_type
        })

        # Return in OpenAI format
        return jsonify({
            "id": "headroom-1",
            "object": "chat.completion",
            "created": int(datetime.now().timestamp()),
            "model": "openai/gpt-oss-120b",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result["answer"]
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["total_tokens"]
            }
        })
    except Exception as e:
        traceback.print_exc()
        return error_response(f"Error: {str(e)}", 500)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)