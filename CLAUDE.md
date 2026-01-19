# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## ⚠️ CRITICAL: Dependency Management & Running Python

**This project uses `uv` for ALL dependency management AND running Python. You MUST use `uv` commands exclusively.**

❌ **NEVER USE:**
- `pip install <package>`
- `pip uninstall <package>`
- `python -m pip install`
- `python script.py` (direct Python execution)
- `python -m module`
- `requirements.txt` manual edits

✅ **ALWAYS USE:**
- `uv sync` - Install/sync dependencies from pyproject.toml
- `uv add <package>` - Add a new dependency
- `uv remove <package>` - Remove a dependency
- `uv run <command>` - Run ANY command in the uv environment
- `uv run python script.py` - Run Python scripts
- `uv run uvicorn app:app` - Run the server
- `uv run pytest` - Run tests
- `uv pip list` - List installed packages (if needed)

## Project Overview

A RAG (Retrieval-Augmented Generation) chatbot system that answers questions about course materials using semantic search (ChromaDB) and AI generation (Anthropic Claude). The system parses structured course documents, embeds content into a vector database, and uses tool calling to retrieve relevant information.

**Technology Stack:**
- Python 3.13+ with `uv` package manager (mandatory)
- FastAPI + Uvicorn (backend)
- ChromaDB (vector database)
- Anthropic Claude API (AI generation)
- Vanilla JavaScript (frontend)

**⚠️ IMPORTANT: All Python execution must use `uv run` prefix.**

## Development Commands

**IMPORTANT: This project uses `uv` for package management AND running Python. ALWAYS use `uv` commands.**

**Key Rules:**
1. Install packages: `uv add <package>` (NOT `pip install`)
2. Run Python: `uv run python script.py` (NOT `python script.py`)
3. Run any command: `uv run <command>` (NOT direct execution)

### Setup & Installation
```bash
# Install uv package manager (if not installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies (DO NOT use pip install)
uv sync

# Create .env file with required credentials
echo "ANTHROPIC_API_KEY=your_key_here" > .env
```

### Running the Application
```bash
# Quick start (recommended)
./run.sh

# Manual start (from project root) - MUST use 'uv run'
cd backend && uv run uvicorn app:app --reload --port 8000

# Access points:
# - Web Interface: http://localhost:8000
# - API Docs: http://localhost:8000/docs
```

### Testing
```bash
# Run all tests
uv run pytest

# Run specific test file
uv run pytest backend/tests/unit/test_ai_generator.py

# Run tests with verbose output
uv run pytest -v

# Run tests with coverage
uv run pytest --cov=backend
```

### Code Quality Tools

This project uses several code quality tools to maintain consistent, high-quality code:

**Tools included:**
- **black**: Code formatter (line length: 100)
- **isort**: Import sorter (compatible with black)
- **flake8**: Linter for style and quality checks
- **mypy**: Static type checker

**Quick commands:**
```bash
# Run all quality checks (formatting, linting, type checking, tests)
./check.sh

# Auto-format code (isort + black)
./format.sh

# Individual tools (if needed)
uv run black backend/          # Format code
uv run isort backend/          # Sort imports
uv run flake8 backend/         # Lint code
uv run mypy backend/           # Type check
```

**Configuration files:**
- `pyproject.toml`: Contains black, isort, and mypy configuration
- `.flake8`: Contains flake8 configuration

**Development workflow:**
1. Make code changes
2. Run `./format.sh` to auto-format your code
3. Run `./check.sh` to verify all quality checks pass
4. Commit your changes

**Pre-commit best practices:**
- Always run `./format.sh` before committing
- Ensure `./check.sh` passes before pushing
- Type checking warnings (mypy) are non-blocking but should be addressed when possible

### Adding Dependencies
When you need to add a new Python package:
```bash
# Add a new dependency (updates pyproject.toml automatically)
uv add <package-name>

# Add a dev dependency
uv add --dev <package-name>

# Remove a dependency
uv remove <package-name>

# After adding/removing, sync the environment
uv sync
```

**NEVER** manually edit `pyproject.toml` dependencies or use `pip install`. Always use `uv add`.

### Running Python Files
**CRITICAL: Always use `uv run` to execute Python scripts or commands.**

```bash
# Run a Python script
uv run python script.py

# Run a Python module
uv run python -m module_name

# Run the FastAPI server
uv run uvicorn app:app --reload

# Run pytest
uv run pytest

# Run any Python command
uv run python -c "import sys; print(sys.version)"
```

❌ **WRONG:**
```bash
python script.py
python -m pytest
uvicorn app:app
```

✅ **CORRECT:**
```bash
uv run python script.py
uv run pytest
uv run uvicorn app:app
```

## Architecture

### RAG Flow
1. **Document Processing** → Parse course docs into structured chunks
2. **Vector Storage** → Embed chunks into ChromaDB (two collections: catalog + content)
3. **Query Handling** → AI generates response using tool calling
4. **Tool Execution** → Search tool queries ChromaDB for relevant content
5. **Response Synthesis** → AI formats final answer with sources

### Component Dependencies
```
app.py (FastAPI)
  └─> rag_system.py (Orchestrator)
       ├─> document_processor.py (Parsing & chunking)
       ├─> vector_store.py (ChromaDB interface)
       │    └─> Two collections:
       │         ├─> course_catalog (metadata for fuzzy course name matching)
       │         └─> course_content (searchable chunks)
       ├─> ai_generator.py (Claude API with tool calling)
       ├─> search_tools.py (Tool definitions & execution)
       │    └─> CourseSearchTool (implements course content search)
       └─> session_manager.py (Conversation history)
```

### Key Architectural Patterns

**Two-Turn Tool Calling Flow**: The AI doesn't receive search results upfront. Instead:
1. First API call: Claude receives query and decides whether to call `search_course_content` tool
2. Tool execution: System executes the search and gets results from ChromaDB
3. Second API call: Claude receives tool results and synthesizes final answer

This allows Claude to autonomously decide what to search for based on the user's question.

**Dual Vector Collections**:
- `course_catalog`: Small collection of course titles/metadata for semantic course name resolution (e.g., "Claude API course" → actual course title)
- `course_content`: Large collection of text chunks with embeddings for semantic search within course materials

**Session Management**: Per-session conversation history stored in-memory (not persistent). Limited to last N exchanges via `MAX_HISTORY` config (default: 2).

**Document Format**: Course files in `/docs` must follow specific structure:
```
Course Title: [title]
Course Link: [url]
Course Instructor: [name]

Lesson 0: [title]
Lesson Link: [url]
[content...]
```

Missing this structure will cause parsing failures in `document_processor.py`.

## Configuration

All settings in `backend/config.py`:
- `ANTHROPIC_API_KEY`: Required API key (from .env)
- `ANTHROPIC_MODEL`: Claude model ID (default: claude-sonnet-4-20250514)
- `EMBEDDING_MODEL`: Sentence transformer model (default: all-MiniLM-L6-v2)
- `CHUNK_SIZE`: Text chunk size for vector storage (default: 800 chars)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 100 chars)
- `MAX_RESULTS`: Maximum search results returned (default: 5)
- `MAX_HISTORY`: Conversation exchanges to remember (default: 2)
- `CHROMA_PATH`: Database storage location (default: ./chroma_db)

## Working with Course Documents

### Adding New Courses
Place course documents in `/docs` directory. Supported formats: `.txt`, `.pdf`, `.docx`

The system auto-loads on startup via `app.py:95`:
```python
rag_system.add_course_folder("../docs", clear_existing=False)
```

To force rebuild ChromaDB from scratch:
```bash
# Delete existing database
rm -rf backend/chroma_db/

# Restart application - will rebuild from /docs
./run.sh
```

Or programmatically (if running a Python script, use `uv run python script.py`):
```python
# In a Python script, run with: uv run python script.py
rag_system.add_course_folder("../docs", clear_existing=True)
```

### Course Document Structure
Documents are parsed by `document_processor.py` which expects:
- Course metadata block at top (Title, Link, Instructor)
- Lesson blocks with numbered lessons (Lesson 0, Lesson 1, etc.)
- Each lesson has title, link, and content

The parser uses regex patterns to extract structure. Any deviation causes parsing failures.

### Chunking Strategy
- Sentence-based chunking with configurable size/overlap
- Context enrichment: Each chunk prefixed with `"Course {title} Lesson {N} content: {chunk}"` for better search relevance
- Handles abbreviations in sentence splitting (won't split on "Dr." or "U.S.")

## API Endpoints

**POST /api/query**
- Request: `{"query": "user question", "session_id": "optional-session-id"}`
- Response: `{"response": "ai answer", "sources": ["course/lesson citations"], "session_id": "uuid"}`
- Uses tool-based search flow with two Claude API calls

**GET /api/courses**
- Response: `{"total_courses": N, "course_titles": [...]}`
- Pulls from `course_catalog` collection in ChromaDB

## Common Modifications

### Changing AI Behavior
Edit system prompt in `backend/ai_generator.py:8` (`SYSTEM_PROMPT` constant). Current prompt instructs Claude to:
- Use search tool only for course-specific questions
- Limit to one search per query
- Provide concise, educational responses
- Avoid meta-commentary about search process

### Adjusting Search Results
- Modify `MAX_RESULTS` in `config.py` to change number of chunks returned
- Adjust similarity thresholds in `vector_store.py` (currently uses ChromaDB defaults)
- Change ranking by modifying ChromaDB query parameters

### Adding New Tools
1. If tool requires new dependencies, add them first: `uv add <package>` (NOT pip install)
2. Create tool class in `search_tools.py` inheriting from `Tool` abstract base class
3. Implement `get_tool_definition()` returning Anthropic tool schema
4. Implement `execute(**kwargs)` with tool logic
5. Register in `rag_system.py:24-25`:
   ```python
   new_tool = YourNewTool(dependencies)
   self.tool_manager.register_tool(new_tool)
   ```
6. Update `ai_generator.py` system prompt with tool usage instructions

### Modifying Chunk Strategy
Adjust chunking behavior in `backend/document_processor.py:25-91`:
- `CHUNK_SIZE` and `CHUNK_OVERLAP` in `config.py` control size/overlap
- Current strategy: sentence-based with overlap
- Alternative: fixed-size character chunks, paragraph-based, or semantic chunking

### Changing Embedding Model
Modify `EMBEDDING_MODEL` in `config.py`. Must be compatible with sentence-transformers library. Options:
- `all-MiniLM-L6-v2` (current, fast, 384-dim)
- `all-mpnet-base-v2` (better quality, 768-dim)
- Any HuggingFace sentence transformer model

Note:
- Changing embedding model requires rebuilding ChromaDB (`clear_existing=True`)
- If adding new model libraries, use `uv add <package>` (NOT pip install)

## Query Flow Summary

```
User Query → FastAPI → RAG System → AI Generator
                                      ↓
                            Claude API Call #1 (with tools)
                                      ↓
                            Claude decides to search
                                      ↓
                            Tool Manager → Search Tool → Vector Store
                                      ↓
                            ChromaDB (embedding + similarity search)
                                      ↓
                            Formatted results returned
                                      ↓
                            Claude API Call #2 (with results)
                                      ↓
                            Final synthesized answer
                                      ↓
                            Response + Sources → Frontend
```

Key: Claude autonomously decides when/how to search. System doesn't pre-fetch results.

## Common Tasks - Quick Reference

All commands below assume you're in the project root directory.

### Start the Application
```bash
# Option 1: Using the script
./run.sh

# Option 2: Manual start
cd backend && uv run uvicorn app:app --reload --port 8000
```

### Add a New Python Package
```bash
# Add to dependencies
uv add package-name

# Add as dev dependency
uv add --dev package-name
```

### Run a Python Script
```bash
# Always use uv run
uv run python path/to/script.py

# NOT: python path/to/script.py  ❌
```

### Debug or Test Code
```bash
# Run pytest
uv run pytest

# Run specific test file
uv run pytest tests/test_file.py

# Run Python with debugger
uv run python -m pdb script.py

# Open Python REPL with project dependencies
uv run python
```

### Code Quality Checks
```bash
# Run all quality checks (recommended before committing)
./check.sh

# Auto-format code
./format.sh

# Individual checks
uv run black --check backend/   # Check formatting without changes
uv run isort --check-only backend/  # Check imports without changes
uv run flake8 backend/          # Lint code
uv run mypy backend/            # Type check
```

### Database Operations
```bash
# Clear and rebuild ChromaDB (delete directory then restart)
rm -rf backend/chroma_db/
./run.sh

# Or use Python script with uv run
uv run python backend/rebuild_db.py  # if such script exists
```

### Check Environment
```bash
# List installed packages
uv pip list

# Show package info
uv pip show package-name

# Check Python version being used
uv run python --version
```

## Platform Notes

- **🚨 Package Manager & Python Execution - READ THIS FIRST**: This project uses `uv` exclusively for ALL operations.

  **Dependency Management:**
  - ❌ WRONG: `pip install requests`, `pip freeze > requirements.txt`
  - ✅ CORRECT: `uv add requests`, managed via `pyproject.toml`

  **Running Python:**
  - ❌ WRONG: `python script.py`, `python -m pytest`, `uvicorn app:app`
  - ✅ CORRECT: `uv run python script.py`, `uv run pytest`, `uv run uvicorn app:app`

  **Rule: NEVER execute Python directly. ALWAYS prefix with `uv run`**

- **Windows Users**: Use Git Bash for running shell commands
- **Python Version**: Requires Python 3.13+ (specified in `.python-version`)
- **ChromaDB Storage**: Persists to `backend/chroma_db/` (gitignored)
- **Session Storage**: In-memory only, lost on restart
- **CORS**: Configured for `allow_origins=["*"]` - restrict for production use
