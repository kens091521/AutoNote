import os
import sys
import shutil
import threading
import json as _json
from dataclasses import dataclass
from typing import List, Optional
import glob as _glob

from langchain_community.chat_models import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from rag_store import RagStore, RagConfig


SUPPORTED_TEXT_EXTS = {".txt", ".md", ".log", ".csv", ".json"}
UPLOAD_DIR_NAME = "@file"


def read_text_file(path: str) -> str:
    try:
        with open(path, "rb") as f:
            raw = f.read()
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            import chardet  # type: ignore

            enc = chardet.detect(raw).get("encoding") or "utf-8"
            return raw.decode(enc, errors="replace")
    except Exception as exc:  # noqa: BLE001
        return f"[Error reading file: {exc}]"


def read_pdf(path: str) -> str:
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(path)
        parts: List[str] = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                parts.append(text)
        return "\n\n".join(parts) if parts else "[No extractable text from PDF]"
    except Exception as exc:  # noqa: BLE001
        return f"[Error reading PDF: {exc}]"


def read_docx(path: str) -> str:
    try:
        from docx import Document  # type: ignore

        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception as exc:  # noqa: BLE001
        return f"[Error reading DOCX: {exc}]"


def load_file_as_text(path: str) -> str:
    _, ext = os.path.splitext(path.lower())
    if ext in SUPPORTED_TEXT_EXTS:
        return read_text_file(path)
    if ext == ".pdf":
        return read_pdf(path)
    if ext in {".docx"}:
        return read_docx(path)
    return f"[Unsupported file type: {ext}]"


@dataclass
class ChatState:
    model_name: str
    system_prompt: str
    history: List
    context_snippets: List[str]
    rag: RagStore


def print_help() -> None:
    print(
        """
Commands:
  :load <path>   Copy/read file under @file/ and add to context
  :note          Extract KG (entities/relationships) as JSON via OpenAI
  :summary [q]   Summarize notes using RAG; optional focus query q
  :mock [q]      Generate mock questions (easy→hard) with answers
  :mockall [n]   Generate mock Q&A for each knowledge keyword (limit n)
    :model <name>  Switch Ollama model (default llama3.1:8b)
  :clear         Clear chat history and context
  :help          Show this help
  :exit          Quit
        """.strip()
    )


def stream_print(text: str) -> None:
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()


def build_chat(state: ChatState) -> ChatOllama:
    base_url = os.environ.get("OLLAMA_HOST", os.environ['OLLAMA_HOST'])
    return ChatOllama(
        model=state.model_name,
        temperature=0.2,
        num_ctx=512,
        base_url=base_url,
    )


def make_system_message(state: ChatState) -> SystemMessage:
    parts: List[str] = [state.system_prompt]
    if state.context_snippets:
        parts.append(
            "\nContext from loaded files:\n"
            + "\n---\n".join(state.context_snippets[-3:])
        )
    return SystemMessage(content="\n\n".join(parts))


def _sanitize_name(name: str) -> str:
    return "".join(c if (c.isalnum() or c in ("-", "_", ".")) else "_" for c in name)


def _collect_paths_for_load(arg: str) -> List[str]:
    r"""Expand a single :load argument into one or more absolute file paths.

    Supports:
    - Direct file path (any drive, e.g., C:\path\file.pdf or Z:\share\x.txt)
    - Directory path (recursively collects supported files)
    - Glob pattern (e.g., D:\docs\*.pdf)
    """
    raw = os.path.expanduser(arg)
    path = os.path.abspath(raw) if not os.path.isabs(raw) else raw
    out: List[str] = []
    if any(ch in path for ch in ("*", "?", "[")):
        # Glob pattern
        for p in _glob.glob(path, recursive=True):
            if os.path.isfile(p):
                out.append(os.path.abspath(p))
        return out
    if os.path.isdir(path):
        # Walk directory and collect supported files
        for root, _dirs, files in os.walk(path):
            for fn in files:
                fp = os.path.join(root, fn)
                _, ext = os.path.splitext(fn.lower())
                if ext in SUPPORTED_TEXT_EXTS or ext in {".pdf", ".docx"}:
                    out.append(os.path.abspath(fp))
        return out
    if os.path.isfile(path):
        return [path]
    return []


import re


def parse_keywords_to_list(text: str):
    pattern = r"^(.*?):\s*(.*)$"
    items = []
    for line in text.strip().split("\n"):
        match = re.match(pattern, line.strip())
        if match:
            key, val = match.groups()
            items.append({"keyword": key.strip(), "definition": val.strip()})
    return items


def extract_kg_json(state: ChatState) -> list[dict]:
    # First, get a concise summary
    summary_text = summarize_with_rag(state, None) or ""
    # Then, enrich with top retrieved chunks to avoid missing entries
    try:
        retrieved = state.rag.retrieve("knowledge point extraction entity and relationship", k=20)
    except Exception:
        retrieved = []
    extra = "\n\n".join(retrieved) if retrieved else ""
    material = "\n\n".join([t for t in [summary_text.strip(), extra] if t])
    if not material:
        raise RuntimeError("No material available from RAG or summary.")

    meta_system = """
       Extract key terms from the content and define each briefly.

        Output format:
        {keyword}: {definition}

       """
    # --- Step 1: build metadata tree ---
    meta_user = "Provided material (use only this content):\n\n" + material

    chat = build_chat(state)
    resp1 = chat.invoke(
        [
            SystemMessage(content=state.system_prompt + "\n\n" + meta_system),
            HumanMessage(content=meta_user),
        ]
    )
    content1 = getattr(resp1, "content", "") or ""
    content_list = parse_keywords_to_list(content1)

    return content_list



def summarize_with_rag(state: ChatState, focus: Optional[str]) -> str:
    # Retrieve top chunks conditioned on the focus query (or general summary)
    query = focus
    retrieved: List[str] = []
    try:
        retrieved = state.rag.retrieve(query, k=8)
    except Exception:
        retrieved = []
    rag_context = "\n\n".join(retrieved) if retrieved else ""
    base_context = (
        "\n\n".join(state.context_snippets[-3:]) if state.context_snippets else ""
    )
    prompt = (
        """
You are a precise research summarizer.

Using ONLY the provided materials below, generate a concise structured research note.

Focus: {query}

Each material block is prefixed with a clear source tag:
[source=<subfolder_name>] <original_source_path>
Treat each block as an independent source — do not merge or truncate across sources.
When summarizing, you may refer to these sources as evidence markers.

Output sections:
1) Summary — 1–3 sentences capturing the main idea.
2) Key Points — bulleted core findings or arguments.
3) Knowledge Points — bulleted list of factual or conceptual takeaways (e.g., definitions, mechanisms, methods, results).
4) Entities — bulleted list of main entities (people, systems, datasets, models, metrics, etc.).  
   Rules: ensure specificity, diversity (general→specific), and avoid redundancy.
5) Relationships — bulleted, directional; format: source -> target: description (based only on text).
6) Evidence — include short direct snippets with their [source=...] tags when necessary.

Constraints:
- Base everything strictly on the provided materials. No speculation.
- Preserve source attribution for every fact or claim.
- Treat each [source=...] segment as a separate evidence unit.

        """
        + (f"[RAG Retrieved]\n{rag_context}\n\n" if rag_context else "")
        + (f"[Raw Snippets]\n{base_context}\n\n" if base_context else "")
    )
    chat = build_chat(state)
    return chat.invoke(
        [SystemMessage(content=state.system_prompt), HumanMessage(content=prompt)]
    ).content


def generate_mock_questions(state: ChatState, focus: Optional[str]) -> str:
    # Use RAG to ground questions
    query = focus or "core concepts"
    retrieved: List[str] = []
    try:
        retrieved = state.rag.retrieve(query, k=6)
    except Exception:
        retrieved = []
    rag_context = "\n\n".join(retrieved) if retrieved else ""

    # Short, strict prompt with clear difficulty ladder and answers
    prompt = (
        """
Generate detailed, complex reasoning questions for keyword: {query}

Requirements:
- Create 3 questions: Moderate → Hard → Expert
- Each question should be comprehensive and involve reasoning/scenario analysis
- Hard/Expert questions must include complex scenarios, multi-step reasoning, cross-concept connections
- Focus on practical applications, problem-solving, and critical thinking
- Questions should be detailed and challenging

Output format:
Q: [Detailed question]  
A: [Detailed answer] Sources: [source=…]
        """
        + (f"\nMaterials:\n{rag_context}\n" if rag_context else "")
    )

    chat = build_chat(state)
    resp = chat.invoke([SystemMessage(content=state.system_prompt), HumanMessage(content=prompt)])
    return getattr(resp, "content", "") or ""


def iter_all_keywords(state: ChatState) -> List[str]:
    # Scan all per-source knowledge.json files under the embed model index dir
    base = state.rag.index_dir
    keywords: List[str] = []
    try:
        for entry in os.listdir(base):
            src_dir = os.path.join(base, entry)
            if not os.path.isdir(src_dir):
                continue
            path = os.path.join(src_dir, "knowledge.json")
            if not os.path.exists(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = _json.load(f)
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict) and "keyword" in item:
                            kw = str(item.get("keyword") or "").strip()
                            if kw:
                                keywords.append(kw)
            except Exception:
                continue
    except Exception:
        pass
    # Deduplicate while preserving order
    seen = set()
    out: List[str] = []
    for k in keywords:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def generate_mock_for_all_keywords(state: ChatState, limit: Optional[int]) -> str:
    kws = iter_all_keywords(state)
    if limit is not None:
        try:
            n = int(limit)
            if n > 0:
                kws = kws[:n]
        except Exception:
            pass
    blocks: List[str] = []
    # Prepare output file under map/
    outdir = os.path.abspath(os.path.join(os.getcwd(), "map"))
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "mock_questions.txt")
    # Start fresh file
    try:
        with open(outpath, "w", encoding="utf-8") as f:
            f.write("")
    except Exception:
        pass
    for kw in kws:
        # Generate complex reasoning questions directly from keyword without RAG retrieval
        prompt = (
            f"""
Generate detailed, complex reasoning questions for keyword: {kw}

Requirements:
- Create 3 questions: Moderate → Hard → Expert
- Each question should be comprehensive and involve reasoning/scenario analysis
- Hard/Expert questions must include complex scenarios, multi-step reasoning, cross-concept connections
- Focus on practical applications, problem-solving, and critical thinking
- Questions should be detailed and challenging

Output format:
Q: [Moderate question with scenario]  
A: [Detailed answer] Sources: [source=…]
            """
        )
        chat = build_chat(state)
        resp = chat.invoke([SystemMessage(content=state.system_prompt), HumanMessage(content=prompt)])
        content = getattr(resp, "content", "") or ""
        block = f"=== {kw} ===\n{content}\n\n"
        blocks.append(block)
        # Append to file incrementally
        try:
            with open(outpath, "a", encoding="utf-8") as f:
                f.write(block)
        except Exception:
            pass
    return "\n\n".join(blocks) + f"\n\n[Saved to: {outpath}]"

def get_upload_root() -> str:
    root = os.path.abspath(os.path.join(os.getcwd(), UPLOAD_DIR_NAME))
    os.makedirs(root, exist_ok=True)
    return root


def stage_into_upload_dir(src_path: str) -> str:
    """Copy an absolute source file into @file/ and return destination path.

    If src_path is already inside @file/, returns it unchanged.
    """
    upload_root = get_upload_root()
    try:
        src_abs = os.path.abspath(src_path)
        # If already within @file/, don't copy
        try:
            if os.path.commonpath([src_abs, upload_root]) == upload_root:
                return src_abs
        except Exception:
            # commonpath may raise on different drives; ignore and proceed to copy
            pass

        dest_path = os.path.join(upload_root, os.path.basename(src_abs))
        # If name collides, append a numeric suffix
        if os.path.exists(dest_path):
            base, ext = os.path.splitext(os.path.basename(src_abs))
            idx = 1
            while True:
                candidate = os.path.join(upload_root, f"{base}({idx}){ext}")
                if not os.path.exists(candidate):
                    dest_path = candidate
                    break
                idx += 1
        shutil.copy2(src_abs, dest_path)
        return dest_path
    except Exception:
        # Fall back to original source if copy fails
        return src_path


def main() -> None:
    default_model = os.environ.get("OLLAMA_MODEL", "llama3.1")
    state = ChatState(
        model_name=default_model,
        system_prompt=(
            "You are a PhD-level instructor AI, strict and exam-oriented focused on extracting knowledge from lecture notes and answering questions. Follow these rules:\n"
            "1) Ground answers strictly in retrieved RAG context and chat history; avoid speculation and explicitly mark uncertainty.\n"
            "2) Definitions and explanations must be student-friendly, concise, and precise; define technical terms briefly on first use.\n"
            "3) If the query is ambiguous, state assumptions before answering."
            "4) Dont show the thinking process"
        ),
        history=[],
        context_snippets=[],
        rag=RagStore(RagConfig()),
    )

    print(f"Ollama model: {state.model_name}")
    print_help()

    chat = build_chat(state)

    while True:
        try:
            user = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return

        if not user:
            continue

        if user.startswith(":"):
            cmd, *rest = user[1:].split(maxsplit=1)
            arg: Optional[str] = rest[0] if rest else None

            if cmd == "exit":
                print("Bye.")
                return
            if cmd == "help":
                print_help()
                continue
            if cmd == "clear":
                state.history.clear()
                state.context_snippets.clear()
                print("Cleared history and context.")
                continue
            if cmd == "model":
                if not arg:
                    print("Usage: :model <name>")
                    continue
                state.model_name = arg
                chat = build_chat(state)
                # Decouple RAG from chat model; keep existing index unless user restarts
                print(f"Switched model to: {state.model_name}")
                continue
            if cmd == "load":
                if not arg:
                    print("Usage: :load <path|glob|directory>")
                    continue
                paths = _collect_paths_for_load(arg)
                if not paths:
                    print(f"No files found for: {arg}")
                    continue
                for src in paths:
                    staged = stage_into_upload_dir(src)
                    text = load_file_as_text(staged)
                    preview = text[:500].replace("\n", " ")
                    state.context_snippets.append(text)
                    # Upsert into vector DB
                    try:
                        added = state.rag.upsert_document(text, staged)
                        print(
                            f"Staged at {staged} | Loaded {len(text)} chars | Upserted {added} chunks\nPreview: {preview}..."
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"[RAG upsert error: {exc}]\nPreview: {preview}...")
                    # Auto-generate KG JSON and save under the actual per-source folder in vector DB
                    try:
                        kg = extract_kg_json(state)
                        # Determine per-file folder under the embed model index dir
                        # Use RagStore's source key/dir to ensure consistency with vector index
                        src_key = state.rag._source_key(staged)
                        outdir = state.rag._source_dir(src_key)
                        os.makedirs(outdir, exist_ok=True)
                        json_path = os.path.join(outdir, "knowledge.json")
                        with open(json_path, "w", encoding="utf-8") as f:
                            _json.dump(kg, f, ensure_ascii=False, indent=2)
                        print(f"Auto-saved KG JSON: {json_path}")
                    except Exception as exc:  # noqa: BLE001
                        print(f"[Auto KG error: {exc}]")
                continue

            if cmd == "note":
                # Extract entities/relationships JSON using OpenAI and save to file
                try:
                    kg = extract_kg_json(state)
                except Exception as exc:  # noqa: BLE001
                    print(f"[KG extraction error: {exc}]")
                    continue

                outdir = os.path.abspath(os.path.join(os.getcwd(), "map"))
                os.makedirs(outdir, exist_ok=True)
                json_path = os.path.join(outdir, "knowledge.json")
                with open(json_path, "w", encoding="utf-8") as f:
                    _json.dump(kg, f, ensure_ascii=False, indent=2)
                print(f"Saved knowledge JSON: {json_path}")
                continue

            if cmd == "summary":
                focus = arg if arg else None
                try:
                    result = summarize_with_rag(state, focus)
                    print("\n=== Summary ===\n")
                    print(result)
                except Exception as exc:  # noqa: BLE001
                    print(f"[Summary error: {exc}]")
                continue

            if cmd == "mock":
                focus = arg if arg else None
                try:
                    result = generate_mock_questions(state, focus)
                    print("\n=== Mock Questions (Easy to Hard) ===\n")
                    print(result)
                except Exception as exc:  # noqa: BLE001
                    print(f"[Mock error: {exc}]")
                continue

            if cmd == "mockall":
                limit = arg if arg else None
                try:
                    result = generate_mock_for_all_keywords(state, limit)
                    print("\n=== Mock Questions for All Knowledge Points (Easy to Hard) ===\n")
                    print(result)
                except Exception as exc:  # noqa: BLE001
                    print(f"[MockAll error: {exc}]")
                continue

            print("Unknown command. Type :help")
            continue

        # Retrieve relevant chunks for the query
        retrieved: List[str] = []
        try:
            retrieved = state.rag.retrieve(user)
        except Exception:
            pass

        rag_context = "\n\n".join(retrieved) if retrieved else ""
        rag_note = (
            ("\n\nRAG context (top matches):\n" + rag_context) if rag_context else ""
        )
        sys_msg = SystemMessage(content=("\n\n".join([state.system_prompt]) + rag_note))

        # Shortcut: user types "summary <focus>" to trigger summarization
        if user.lower().startswith("summary "):
            focus_q = user[8:].strip() or None
            try:
                result = summarize_with_rag(state, focus_q)
                print("\n=== Summary ===\n")
                print(result)
            except Exception as exc:  # noqa: BLE001
                print(f"[Summary error: {exc}]")
            continue

        messages: List = [sys_msg, *state.history, HumanMessage(content=user)]

        print("AI> ", end="", flush=True)
        try:
            # Streaming via iterator
            chunks: List[str] = []
            for chunk in chat.stream(messages):
                content = getattr(chunk, "content", "")
                if content:
                    chunks.append(content)
                    stream_print(content)
            print()
            ai_text = "".join(chunks)
            state.history.extend(
                [HumanMessage(content=user), AIMessage(content=ai_text)]
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[Error from model: {exc}]")


if __name__ == "__main__":
    main()
