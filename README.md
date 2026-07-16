# World Games Knowledge GPT 🏆

A premium RAG-augmented (Retrieval-Augmented Generation) AI workspace that compiles rules, facts, strategies, and logic for global sports and games. Built with Python, Streamlit, SQLite, and Ollama.

---

## 🌟 Features

- **Semantic Retrieval Engine**: Vectorized NumPy Cosine Similarity calculation querying a local SQLite database for sub-millisecond document matching.
- **Polished Slate-Indigo UI/UX**: Rebuilt with a responsive dark-mode theme, smooth hover effects, container cards, and intuitive sidebar dashboard settings.
- **Modern Streaming Chat**: Uses native Streamlit chat message structures to support fluid responses, rich Markdown formatting (lists, tables, code blocks), and source citation expanders.
- **Knowledge Dashboard & Ingestion**:
  - Run one-time training on primary datasets (`game_data.txt`).
  - Clean or delete cached game categories.
  - Upload custom `.txt` files to index and embed new games.
  - Visualize database count distribution using built-in chart modules.

---

## 🛠️ Architecture Overview

The system runs completely locally without external cloud dependencies:

```mermaid
flowchart TD
    User([User Query]) --> ChatUI[Streamlit Chat Page]
    ChatUI --> Embed[Ollama Embedding Model]
    Embed --> CosSim[Vector NumPy Cosine Similarity]
    SQLite[(SQLite Vector Database)] -.->|Cached Embeddings| CosSim
    CosSim -->|Top N Sources| LLMPrompt[Augmented System Prompt]
    LLMPrompt --> LLM[Ollama Llama-3.2-1B]
    LLM -->|Stream Tokens| ChatUI
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
- **Python**: Version `3.8` to `3.12` is recommended.
- **Ollama**: Download and install [Ollama](https://ollama.com). Ensure the server is running on `http://localhost:11434`.

Pull the required models in your terminal:
```bash
# Pull the embedding model
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf

# Pull the language model
ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF
```

### 2. Project Installation
Clone or navigate to the workspace, create a virtual environment, and install dependencies:

```bash
# Create a virtual environment
python -m venv .venv

# Activate it (Windows Powershell)
.venv\Scripts\Activate.ps1

# Activate it (Mac/Linux)
source .venv/bin/activate

# Install dependencies using uv or pip
pip install -r pyproject.toml
# Or run with Streamlit/Ollama/Pandas/NumPy directly:
pip install streamlit ollama pandas numpy
```

---

## 💻 Running the App

Start the Streamlit server:
```bash
streamlit run Streamlit-app.py
```
Open your browser and navigate to `http://localhost:8501`.

### Training the Database
Before the first search, go to the **Knowledge & Training Dashboard** tab and click **Run One-Time Training**. This processes and indexes the game datasets into your local `sports_vector_db.db`.

---

## 🌐 Cloud Deployment (Recommended)

Since Streamlit requires a persistent server connection (via WebSockets), it is **not supported natively on Vercel**. Instead, the easiest and most robust method is to use **Streamlit Community Cloud**:

1. Push your repository to **GitHub** (see instructions below).
2. Go to [share.streamlit.io](https://share.streamlit.io) and log in with your GitHub account.
3. Click **New App**, select your repository, branch, and entry point file (`Streamlit-app.py`).
4. Click **Deploy**!

> [!IMPORTANT]
> **Production Ollama Endpoint**: Since hosting platforms do not have access to your local Ollama instance (`localhost:11434`), you will need to host Ollama on an accessible remote server (e.g., RunPod, AWS, or an API gateway) and update the client endpoint configuration, or use an API integration (like OpenAI or Groq) for live production environments.

---

## 📦 GitHub Repository Setup

To upload your files to GitHub, run the following commands in your project folder:

```bash
# Initialize git
git init

# Stage all files
git add .

# Commit
git commit -m "Initialize World Games Knowledge GPT"

# Create a repository on GitHub (or use the GitHub Web UI)
# If you have the GitHub CLI installed:
gh repo create world-games-gpt --public --source=. --remote=origin --push
```
