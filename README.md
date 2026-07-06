# AutoNote

AutoNote is a local AI note assistant built around Ollama and retrieval-augmented generation (RAG). It helps you load lecture notes or documents, extract knowledge points, generate summaries, and create practice questions from your own materials.

The project is designed for offline-friendly study workflows and is especially useful when you want a fast command-line assistant for note review, revision, and self-testing.

## What It Does

AutoNote can:

- Load text, PDF, DOCX, CSV, and JSON files into a local knowledge base
- Build per-file RAG indexes so answers stay grounded in your source materials
- Summarize notes into structured study output
- Extract keywords and knowledge points from loaded documents
- Generate mock questions and answers from core concepts
- Switch Ollama models without rebuilding the knowledge base
- Save generated knowledge data for later review

## Why This Project Is Useful

AutoNote is useful when you want a personal study assistant that:

- keeps your data local
- answers from your own documents instead of general web knowledge
- creates study notes and revision questions automatically
- works in terminal-based or container-based environments
- can be extended easily for new document types or workflows

## Project Structure

    AutoNote/
    ├─ docker-compose.yml        # Orchestrates Ollama and the CLI app
    ├─ run.bat                   # Windows helper for launching the project
    ├─ README.md                 # Project overview and usage guide
    ├─ app/
    │  ├─ cli_chat.py            # Main command-line chat and note workflow
    │  ├─ rag_store.py           # RAG storage, embedding, and retrieval logic
    │  ├─ requirements.txt       # Python dependencies for the app
    │  ├─ Dockerfile             # Container image for the CLI app
    │  ├─ @file/                 # Staging area for imported files
    │  ├─ @sentence-transformers_all-MiniLM-L6-v2/  # Embedding index storage
    │  └─ map/                   # Generated notes and mock question outputs
    └─ ollama/
       └─ Dockerfile             # Ollama container image

## Main Workflow

1. Load files into the assistant with the load command.
2. AutoNote stores the file content in a local vector index.
3. The system extracts knowledge points and saves them as JSON.
4. You can ask questions, request summaries, or generate mock questions.
5. Results stay tied to the documents you loaded.

## Requirements

- Python 3.10 or newer
- Ollama installed locally or available through Docker
- A compatible model such as llama3.1
- Optional GPU support for faster inference when running Ollama in Docker

## Installation

### Local Python Setup

From the app folder:

    pip install -r requirements.txt

### Docker Setup

If you prefer containers, use docker compose from the project root:

    docker compose up --build

## Running the App

### Windows

Use the provided batch file if your environment is already configured:

    run.bat

### Python CLI

Run the main chat application directly from the app folder:

    python cli_chat.py

### Docker Compose

The compose file starts:

- Ollama service
- model initialization service
- CLI service

The CLI connects to Ollama through the internal Docker network.

## CLI Commands

Inside the assistant, type the following commands:

- :help - Show available commands
- :load <path> - Load a file, directory, or glob pattern into the knowledge base
- :note - Extract knowledge points and save them as JSON
- :summary [query] - Create a structured summary, optionally focused on a topic
- :mock [query] - Generate mock study questions with answers for a topic
- :mockall [n] - Generate mock questions for all known keywords, optionally limited to n items
- :model <name> - Switch the Ollama model
- :clear - Clear chat history and loaded context
- :exit - Quit the application

You can also type plain questions to chat with the model using RAG-backed context.

## Output Locations

AutoNote writes generated files into these folders:

- app/@file/ - Imported source files staged for processing
- app/@sentence-transformers_all-MiniLM-L6-v2/ - Local vector index data
- app/map/ - Generated knowledge files and mock question text

## Development Notes

The codebase is intentionally simple so it can be extended quickly. Good next improvements include:

- adding a small graphical interface on top of the current CLI
- improving prompt templates for different note types
- adding more document loaders
- adding tests for file ingestion and retrieval behavior
- adding configurable output formatting for summaries and question sets

## Troubleshooting

If the assistant cannot connect to Ollama, check the following:

- Ollama is running
- OLLAMA_HOST is set correctly for your environment
- the selected model exists in Ollama
- your Docker container or local shell can reach port 11434

If file loading fails, confirm that:

- the file type is supported
- the path exists
- the file is not locked by another program
- the source has readable text content

## Suggested First Steps

1. Start Ollama.
2. Launch the CLI.
3. Load one or two study files.
4. Try :summary and :mock on a topic.
5. Review the generated knowledge JSON in the map folder.

## License

Add a license section here if you want to publish or share the project publicly.
