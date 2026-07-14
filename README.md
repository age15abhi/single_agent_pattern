# Hello World Agentic Framework & RAG Service

A multi-agent development project showcasing production-grade AI agents, tool integration, dependency injection, and a Retrieval-Augmented Generation (RAG) pipeline built using **PydanticAI**, the **Google GenAI SDK**, and **ChromaDB**.

---

## 🚀 What is Created in this Project

This project contains two primary applications under the `src/` directory:

### 1. Hello World Agents (`src/hello_world`)
A collection of simple-to-intermediate agent architectures demonstrating the foundational capabilities of PydanticAI:
*   **Simple Greeter Agent** (`src/hello_world/agents/hello.py`): A lightweight agent designed to greet the user and suggest activities based on mood/interests, outputting a structured Pydantic response.
*   **SQL Expert Agent** (`src/hello_world/agents/sql_agent.py`): Demonstrates runtime context injection via `DatabaseDeps`. It safely maps user queries into read-only SQL `SELECT` queries with explanations, ensuring data safety.
*   **Weather & Math Agent** (`src/hello_world/agents/weather_agent.py`): Integrates multiple tools to handle complex user requests:
    *   **Weather Tool**: Integrates OpenWeatherMap's Geocoding and Weather APIs to fetch live weather details.
    *   **Math Tool**: Evaluates mathematical expression strings securely using Python's Abstract Syntax Tree (AST), preventing arbitrary code execution.

### 2. RAG Service (`src/rag_service`)
A complete Retrieval-Augmented Generation (RAG) system with a local persistent vector store:
*   **Persistent ChromaDB Storage**: Stores chunked text embeddings side-by-side with metadata in a local vector database.
*   **Embedding Pipeline**: Generates high-quality vector embeddings using Google's `gemini-embedding-2` model via the `google-genai` SDK.
*   **QA RAG Agent** (`src/rag_service/agents/qa_agent.py`): A structured AI assistant configured to perform retrieval query lookup, ground its response strictly in the retrieved snippets, and return structured citations detailing confidence levels and source references.

---

## 📁 Project Tree Structure

```text
hello-world-agent/
├── .env                    # Local environment secrets (API Keys)
├── .gitignore              # Git ignored files & folders
├── .python-version         # Python version configuration file
├── install.cmd             # Windows setup helper for CLI tools
├── pyproject.toml          # Project configuration, metadata, and dependencies
├── README.md               # Project documentation (this file)
├── uv.lock                 # Dependency lockfile
├── chromadb_data/          # Persistent ChromaDB vector database files (Git ignored)
└── src/                    # Application source code
    ├── hello_world/        # Hello World and Weather Agent workspace
    │   ├── __init__.py
    │   ├── main.py         # Entrypoint to run the Weather/Math agent pipeline
    │   ├── agents/         # AI Agent definitions
    │   │   ├── __init__.py
    │   │   ├── hello.py        # Concise greeting agent returning structured data
    │   │   ├── sql_agent.py    # SQL query builder utilizing Database dependency injection
    │   │   └── weather_agent.py# Multi-tool agent supporting weather and safe AST math
    │   ├── models/         # Pydantic schemas
    │   │   └── schema.py       # WeatherInfo and AssistantResponse definitions
    │   └── tools/          # Tool definitions
    │       ├── __init__.py
    │       ├── calculate_tool.py   # AST-based safe math calculator
    │       └── get_weather_tool.py # OpenWeatherMap API integrations
    └── rag_service/        # Retrieval-Augmented Generation workspace
        ├── __init__.py
        ├── main.py         # Embeds documents, updates vector database, runs query
        ├── agents/         # Grounded QA Agent
        │   ├── __init__.py
        │   └── qa_agent.py     # RAG QA Agent with document source attribution
        ├── models/         # Pydantic & Dataclass models for RAG
        │   ├── __init__.py
        │   └── schema.py       # RAGDeps, SourceReference, and QAResponse schemas
        └── tools/          # Retrieval tools
            ├── __init__.py
            └── retrieval.py    # Embeds queries and queries ChromaDB vector store
```

---

## 🛠️ Project Setup

Follow these steps to set up and run the project locally.

### Prerequisites
*   **Python**: `>= 3.10` (configured for `requires-python = ">=3.14"` in `pyproject.toml`, but runs perfectly fine on Python `3.10+` environments).
*   **uv**: Highly recommended for fast package installation. Install it via:
    ```bash
    pip install uv
    ```
    *(Alternatively, standard python `pip` and `venv` can be used)*

### Installation

1.  **Clone the Repository**
    ```bash
    git clone <repository-url>
    cd hello-world-agent
    ```

2.  **Synchronize Dependencies**
    Using `uv` (recommended):
    ```bash
    uv sync
    ```
    *This automatically creates a virtual environment `.venv` and installs all dependencies defined in `pyproject.toml`.*

    Using standard `pip`:
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    pip install -e .
    ```

3.  **Configure Environment Variables**
    Create a `.env` file in the root of the project:
    ```env
    GOOGLE_API_KEY="YOUR_GOOGLE_GENAI_API_KEY"
    WEATHER_API_KEY="YOUR_OPENWEATHERMAP_API_KEY"
    ```
    *   `GOOGLE_API_KEY` is required to communicate with Gemini models. Get one from Google AI Studio.
    *   `WEATHER_API_KEY` is required for the weather agent's weather tool. Get a free one from OpenWeatherMap.

---

## 🏃 How to Run the Project

You can run individual agent pipelines using `uv run` (or python directly after activating the virtual environment).

### Running Hello World / Weather Agents

*   **Weather and Math Pipeline** (Entrypoint):
    ```bash
    uv run src/hello_world/main.py
    ```

*   **Run Hello/Greeter Agent**:
    ```bash
    uv run python src/hello_world/agents/hello.py
    ```

*   **Run SQL Agent**:
    ```bash
    uv run python src/hello_world/agents/sql_agent.py
    ```

*   **Run Weather Agent directly**:
    ```bash
    uv run python src/hello_world/agents/weather_agent.py
    ```

### Running the RAG Service

The RAG service will check if the ChromaDB database already contains document chunks. If empty, it automatically splits the text, generates embeddings, loads them into the database, and performs a similarity query.

*   **Run RAG Service with Default Query**:
    ```bash
    uv run src/rag_service/main.py
    ```

*   **Run RAG Service with a Custom Query**:
    ```bash
    uv run src/rag_service/main.py "Tell me about Google Gemini 1.5 Flash capabilities"
    ```
