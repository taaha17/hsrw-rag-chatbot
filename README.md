# Zero: AI Academic Advisor

A local chatbot that answers Rhine-Waal University students' questions about their timetable, modules and study requirements for the Infotronic Systems Engineering program. It runs fully on your own machine with Ollama, so no questions or data leave your computer.

[![CI](https://github.com/taaha17/hsrw-rag-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/taaha17/hsrw-rag-chatbot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-green)
![License](https://img.shields.io/badge/license-MIT-yellow)

![Zero answering a timetable question and a module prerequisite question](docs/screenshot.png)

<!-- To swap in a screen recording, save it as docs/demo.gif and point the image above to it. -->

---

## Features

- **Understands the question first**: works out whether you are asking about your timetable, the modules in a semester, details of one module, or something general, and picks the right data source.
- **Exact timetable answers**: class times, rooms, professors and building locations come straight from the parsed schedule, not from the language model's memory.
- **Module guidance**: module lists per semester, electives, credits, prerequisites and descriptions from the module handbook.
- **Web chat interface**: Gradio app with conversation history and follow-up suggestions.
- **Local and private**: the language model and embeddings run in Ollama on your machine.

---

## How it works

```mermaid
flowchart TD
    Q[Student question] --> I{Intent routing<br/>logic_engine.py}
    I -->|schedule| S[Timetable lookup<br/>data/class_schedule.json]
    I -->|modules_list| M[Module list lookup<br/>data/module_map.json]
    I -->|module_info| R[Hybrid retrieval<br/>BM25 + ChromaDB]
    I -->|general| R
    S --> P[Prompt with the exact data]
    M --> P
    R --> P
    P --> L[Llama 3.2 via Ollama]
    L --> A[Answer]
```

1. **Ingestion** (`ingest.py`) reads the official PDFs in `data/`. It parses the class schedule into structured JSON (day, time, room, professor) by placing each word in its table column by position, so module and lecturer names that wrap onto a second line are joined correctly, builds a module code to name map from the module handbook, and stores chunks of the handbook and the examination regulations as embeddings in a ChromaDB vector database.
2. **Intent routing** (`logic_engine.py`) classifies each question with keyword rules, extracts the semester ("3rd semester", "winter") and fuzzy-matches module names to module codes (for example "signals and systems" to `CI_3.02`).
3. **Structured lookup** answers timetable and module list questions directly from the JSON files, so times and rooms are exact.
4. **Hybrid retrieval** answers detailed module questions by combining keyword search (BM25) with semantic search (ChromaDB, `all-minilm` embeddings), weighted 50/50.
5. **Generation** (`chat.py`) sends the retrieved facts and the conversation history to `llama3.2` in Ollama with instructions to answer only from the supplied data.

---

## Quick start

### Prerequisites

- Python 3.13
- [Ollama](https://ollama.com/) running locally

### Install

```bash
git clone https://github.com/taaha17/hsrw-rag-chatbot.git
cd hsrw-rag-chatbot

python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate    # Linux / macOS

pip install -r requirements.txt

ollama pull all-minilm
ollama pull llama3.2
```

### Run

```bash
python run.py
```

On the first start this builds the vector database from the PDFs, then opens the web interface at http://localhost:7860.

- `python run.py --force` re-ingests the PDFs before starting.
- `python run.py --ingest` only runs ingestion.

---

## Run with Docker

The image contains the app only. Ollama keeps running on your machine (or any server you point it to), and the container reaches it through the `OLLAMA_URL` environment variable (default `http://host.docker.internal:11434`).

```bash
ollama pull all-minilm
ollama pull llama3.2

docker build -t zero .
docker run --name zero -p 7860:7860 zero
```

Then open http://localhost:7860. The first start builds the vector database inside the container; `docker start -a zero` reuses it on later runs.

- **Ollama on another host**: `docker run --name zero -p 7860:7860 -e OLLAMA_URL=http://my-server:11434 zero`
- **Linux hosts**: add `--add-host=host.docker.internal:host-gateway` to `docker run`, and start Ollama with `OLLAMA_HOST=0.0.0.0` so it accepts connections from the container.

---

## Example questions

**Timetable**
- "What classes do I have today?"
- "When is my Signals and Systems lecture?"
- "Show me my Tuesday schedule"

**Modules**
- "What modules are in semester 3?"
- "Tell me about Machine Learning"
- "What are the prerequisites for Embedded Systems?"

---

## Evaluation

Routing decides which data the language model sees: if a timetable question is not linked to the right module, the model gets no schedule data and has to guess. `python eval/routing_eval.py` runs fixed sets of student questions through the routing and lookup code (no Ollama needed) and reports three numbers:

- **Intent**: the question goes to the right route (timetable, module list, module details, general).
- **Module match**: the question is linked to the right module code.
- **Timetable hit**: a timetable question about one module actually finds its classes.

Results before and after reworking the matching code (December 2026):

| Question set | Questions | Intent | Module match | Timetable hit |
|---|---|---|---|---|
| Dev set, used while making the changes | 31 | 87% → 100% | 53% → 100% | 44% → 100% |
| Held-out set, written before the changes | 31 | 77% → 100% | 62% → 95% | 73% → 100% |
| Blind set, written by a separate language model that never saw the code | 40 | 70% → 90% | 75% → 96% | 67% → 92% |

The blind set is the fairest measure: its questions and labels came from a model that only saw the intent definitions and the module list, and it was not used to tune anything. Its remaining misses are listed by the script, for example "where is the campus cafeteria" is still sent to the timetable because of the word "where".

Timetable parsing was measured separately: the earlier text-based parser extracted 27 of the 48 classes in the schedule PDF fully correctly (it dropped every class starting before 10:00 and cut long names short); the column-based parser extracts all 48, checked row by row against the PDF and locked in by a test.

What changed in routing: keywords now match whole words only (the keyword `ects` used to fire inside "subjects"), module names are scored by shared words with common words like "systems" weighted down, and timetable rows whose names the PDF parser cut short ("Physics: Mechanics, Electricity and") are still linked to their module.

---

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests in `tests/` cover intent routing, semester extraction, module name matching, timetable lookups and the Ollama HTTP calls. Ollama is replaced with fakes, so the suite runs without a model server. GitHub Actions runs lint and tests on every push and pull request, and checks that the Docker image builds.


### Project structure

```
hsrw-rag-chatbot/
├── app.py            # Gradio web interface and query handling
├── chat.py           # prompt building and Ollama chat calls (also a CLI chat loop)
├── logic_engine.py   # intent detection, semester extraction, module matching, timetable filters
├── ingest.py         # PDF parsing, JSON export and vector database creation
├── config.py         # paths, model names, OLLAMA_URL, logging setup
├── utils.py          # Ollama embeddings over HTTP
├── run.py            # start script: ingest if needed, then launch the app
├── data/             # source PDFs and the parsed JSON files
├── tests/            # pytest suite
├── eval/             # routing evaluation with dev, held-out and blind question sets
└── logs/             # runtime log files (*.log is ignored by git)
```

### Logs

Runtime logs are written to `logs/`: `zero_chat.log` (conversations), `zero_debug.log` (errors and system events) and `zero_prompts.log` (prompts sent to the model). See `logs/README.md` for details.

---

## Troubleshooting

**"Could not connect to Ollama"**: start Ollama (`ollama serve`) and check that both models are listed with `ollama list`. In Docker, check `OLLAMA_URL`.

**Empty timetable answers**: run `python run.py --force` to re-ingest the PDFs.

---

## License

MIT, see [LICENSE](LICENSE).
