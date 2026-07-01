<div align="center">

# 🚀 Headroom

### Intelligent LLM Context Compression System for Faster, Cheaper AI Applications

<p align="center">
Reduce prompt size, latency, and inference cost by automatically compressing context before it reaches any Large Language Model.
</p>

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Flask](https://img.shields.io/badge/Framework-Flask-black?logo=flask)
![FAISS](https://img.shields.io/badge/Retrieval-FAISS-green)
![Sentence Transformers](https://img.shields.io/badge/Embeddings-SentenceTransformers-orange)
![Groq](https://img.shields.io/badge/LLM-Groq-red)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

</div>

---

# 📖 Overview

Large Language Models become slower and more expensive as prompt size increases.

**Headroom** is an intelligent **context compression layer** that sits between any application and an LLM provider, automatically reducing prompt size before inference while preserving the most important information.

Instead of sending raw retrieved documents directly to an LLM, Headroom compresses the context using specialized compression engines, resulting in lower token usage, reduced inference cost, and faster responses.

---

# ✨ Features

🧠 Automatic Context Compression

⚡ Lower Token Usage

💰 Reduced API Cost

🚀 Faster Inference

📄 Intelligent RAG Compression

💻 Continue.dev Integration

🌐 Interactive Flask Web Application

📊 Performance Analytics Dashboard

---

# 🏗️ System Architecture

```text
              User Query
                   │
                   ▼
          Retrieve Documents
                   │
                   ▼
            Content Router
                   │
     ┌─────────────┼─────────────┐
     ▼             ▼             ▼
 SmartCrusher   CodeCompressor   Kompress
     │             │             │
     └─────────────┼─────────────┘
                   ▼
       Compressed Context
                   │
                   ▼
              LLM Provider
                   │
                   ▼
             Final Response
```

---

# 🚀 Compression Engines

| Engine | Purpose | Compression |
|---------|----------|-------------|
| 🧱 SmartCrusher | JSON & Structured Data | 70–95% |
| 💻 CodeCompressor | Source Code | Syntax Preserved |
| 📄 Kompress | Natural Language | 12–35% |

The **Content Router** automatically detects the input type and routes it to the appropriate compression engine.

---

# 📂 Repository Structure

```text
Headroom/

├── Headroom Introduction/
│
├── Headroom Architecture (Colab)/
│   ├── Documentation/
│   ├── Code/
│   └── Evaluation Result/
│
├── Headroom Demonstration/
│   ├── Code/
│   ├── templates/
│   ├── static/
│   └── data/
│
├── Headroom Integration With Continue Dev/
│   ├── Code/
│   ├── templates/
│   └── data/
│
└── README.md
```

---

# 📚 Project Components

## 📌 1. Headroom Architecture

Research notebook implementing the complete compression pipeline.

Features:

- FAISS Vector Retrieval
- Sentence Transformer Embeddings
- Context Compression
- Prompt Construction
- Evaluation Pipeline

Environment:

- Google Colab
- NVIDIA T4 GPU
- GPT-OSS-20B (Groq)

---

## 📌 2. Flask Demonstration

Interactive web application supporting:

✅ General Prompting

✅ Compressed Prompting

✅ Retrieval-Augmented Generation

✅ Performance Dashboard

Users can upload documents, ask questions, and compare compressed versus original prompts.

---

## 📌 3. Continue.dev Integration

A local OpenAI-compatible proxy that integrates Headroom directly into **VS Code Continue.dev**.

Supported providers include:

- Groq
- OpenAI
- OpenRouter
- Anthropic
- Together AI
- Ollama
- Custom OpenAI-compatible APIs

Every request is compressed before reaching the language model.

---

# 📊 Evaluation Results

The compression pipeline was evaluated using **30 Retrieval-Augmented Generation (RAG) queries** across five technical domains.

| Metric | Value |
|----------|--------|
| Queries Evaluated | 30 |
| Average Tokens Saved | **239.1** |
| Total Tokens Saved | **7,173** |
| Average Prompt Reduction | **15.87%** |

---

# 📈 Workflow

```text
User Question

↓

Vector Search

↓

Top-K Documents

↓

Context Compression

↓

Prompt Assembly

↓

LLM

↓

Response
```

---

# 🌍 Supported Domains

The evaluation includes datasets from multiple technical fields.

- 🤖 Artificial Intelligence
- 📊 Business Intelligence
- 💻 High Performance Computing
- 🔗 Blockchain
- 🔬 Basic Science

---

# 💻 Technologies Used

| Technology | Purpose |
|------------|----------|
| 🐍 Python | Programming Language |
| 🌐 Flask | Web Application |
| 🤖 Groq | LLM Provider |
| 📚 Sentence Transformers | Embeddings |
| 📦 FAISS | Vector Retrieval |
| 📊 Pandas | Data Processing |
| 🔢 NumPy | Numerical Computing |
| 🎯 Tiktoken | Token Counting |
| ☁️ Google Colab | Model Evaluation |

---

# ⚙️ Installation

Clone the repository.

```bash
git clone https://github.com/<your-username>/Headroom.git
```

Install dependencies.

```bash
pip install -r requirements.txt
```

Run the Flask application.

```bash
python app.py
```

Open

```
http://127.0.0.1:5000
```

---

# 🔐 Security

Before publishing:

- Remove API keys
- Replace `config.json` with `config.example.json`
- Ignore `history.json`
- Never commit `.env` files

Recommended `.gitignore`

```
data/config.json
data/history.json
.env
venv/
__pycache__/
```

---

# 🚀 Future Improvements

- Streaming Compression
- Adaptive Compression Policies
- Multi-Agent Compression
- Benchmark Against LLMLingua
- Kubernetes Deployment
- Browser Extension
- VS Code Marketplace Extension
- Enterprise Analytics Dashboard

---

# 👨‍💻 Author

**Your Name**

GitHub: *https://github.com/Aditya728-ace*

LinkedIn: *https://www.linkedin.com/in/aditya-ahirrao-733b6026b/*

---

<div align="center">

### ⭐ If you found this project useful, consider giving it a Star!

### 🚀 *Compress More. Spend Less. Think Faster.*

Built with ❤️ using Flask, FAISS, Groq & Headroom.

</div>
