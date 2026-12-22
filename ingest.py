"""GitHub repo download karke code + docs ko ChromaDB mein index karta hai."""
import io
import re
import time
import uuid
import zipfile
from pathlib import PurePosixPath
from urllib.parse import quote

import requests
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

# --- Settings (zaroorat ho to badlo) ---
EMBED_MODEL = "gemini-embedding-001"
MAX_ZIP_MB = 100
MAX_FILE_KB = 200
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
BATCH_SIZE = 20

LANGUAGES = {
    ".py": Language.PYTHON, ".js": Language.JS, ".jsx": Language.JS,
    ".ts": Language.TS, ".tsx": Language.TS, ".java": Language.JAVA,
    ".go": Language.GO, ".rs": Language.RUST, ".c": Language.C, ".h": Language.C,
    ".cpp": Language.CPP, ".hpp": Language.CPP, ".cs": Language.CSHARP,
    ".rb": Language.RUBY, ".php": Language.PHP, ".kt": Language.KOTLIN,
    ".swift": Language.SWIFT, ".scala": Language.SCALA, ".md": Language.MARKDOWN,
}
OTHER_EXT = {".txt", ".rst", ".mdx", ".toml", ".yaml", ".yml", ".json", ".ini",
             ".cfg", ".sh", ".sql", ".html", ".css", ".vue", ".svelte", ".ipynb"}
SPECIAL_NAMES = {"dockerfile", "makefile", "license"}
SKIP_DIRS = {".git", "node_modules", "dist", "build", "vendor", "venv", ".venv",
             "__pycache__", "target"}
SKIP_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock"}


def parse_repo_url(url: str) -> str:
    """'https://github.com/owner/repo' -> 'owner/repo'"""
    match = re.match(
        r"^(?:https?://)?(?:www\.)?github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?(?:[/?#].*)?$",
        url.strip(),
    )
    if not match:
        raise ValueError("Please enter a link like https://github.com/owner/repo")
    return f"{match[1]}/{match[2]}"


def download_zip(repo: str) -> zipfile.ZipFile:
    """Default branch ka zip. Ye GitHub API ki rate limit use nahi karta."""
    url = f"https://codeload.github.com/{repo}/zip/HEAD"
    with requests.get(url, stream=True, timeout=60) as resp:
        if resp.status_code == 404:
            raise ValueError("Repo not found. Only public repos are supported.")
        resp.raise_for_status()
        data = io.BytesIO()
        for block in resp.iter_content(1 << 20):
            data.write(block)
            if data.tell() > MAX_ZIP_MB * 1024 * 1024:
                raise ValueError(f"Repo zip is larger than {MAX_ZIP_MB} MB.")
    return zipfile.ZipFile(data)


def wanted(path: PurePosixPath) -> bool:
    if SKIP_DIRS.intersection(path.parts[:-1]) or path.name in SKIP_FILES:
        return False
    if ".min." in path.name:
        return False
    ext = path.suffix.lower()
    return ext in LANGUAGES or ext in OTHER_EXT or path.name.lower() in SPECIAL_NAMES


def priority(path: str):
    """Limit lagne par pehle README, phir docs aur upar wale folders."""
    p = PurePosixPath(path)
    is_readme = p.name.lower().startswith("readme")
    is_test = any("test" in part.lower() for part in p.parts)
    return (not is_readme, is_test, len(p.parts), path)


def split_file(path: str, text: str, base_url: str) -> list[Document]:
    lang = LANGUAGES.get(PurePosixPath(path).suffix.lower())
    options = dict(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                   add_start_index=True)
    splitter = (RecursiveCharacterTextSplitter.from_language(lang, **options)
                if lang else RecursiveCharacterTextSplitter(**options))
    docs = splitter.create_documents([text])
    for doc in docs:
        start = text.count("\n", 0, max(doc.metadata["start_index"], 0)) + 1
        end = start + doc.page_content.count("\n")
        doc.metadata = {
            "path": path,
            "label": f"{path} (lines {start}-{end})",
            "url": f"{base_url}/{quote(path)}?plain=1#L{start}-L{end}",
        }
        # File ka naam bhi embed ho, taaki "app.py kya karta hai" jaise sawaal match hon
        doc.page_content = f"File: {path}\n{doc.page_content}"
    return docs


def load_chunks(repo: str, max_chunks: int):
    archive = download_zip(repo)
    # GitHub zip ke comment mein commit SHA hota hai, isse links permanent rehte hain
    ref = archive.comment.decode() or "HEAD"
    base_url = f"https://github.com/{repo}/blob/{ref}"

    files = {}
    for info in archive.infolist():
        if info.is_dir() or info.file_size > MAX_FILE_KB * 1024:
            continue
        path = info.filename.split("/", 1)[-1]  # top folder hatao
        if wanted(PurePosixPath(path)):
            files[path] = info

    chunks, used, truncated = [], [], False
    for path in sorted(files, key=priority):
        text = archive.read(files[path]).decode("utf-8", errors="ignore")
        if not text.strip() or "\x00" in text:
            continue
        new = split_file(path, text, base_url)
        if len(chunks) + len(new) > max_chunks:
            truncated = True
            continue
        chunks += new
        used.append(path)
    if not chunks:
        raise ValueError("No readable code or docs found in this repo.")
    return chunks, used, truncated


def with_retry(action, on_wait, attempts=6):
    """Free tier ki rate limit (429) aane par ruk kar dobara try karo."""
    for attempt in range(attempts):
        try:
            return action()
        except Exception as error:
            message = str(error)
            limited = "429" in message or "RESOURCE_EXHAUSTED" in message
            if not limited or attempt == attempts - 1 or "PerDay" in message:
                raise
            on_wait(30 + attempt * 15)
            time.sleep(30 + attempt * 15)


def build_index(repo: str, api_key: str, max_chunks: int, progress):
    """progress(fraction, message) UI ko update karta hai."""
    progress(0.0, "Downloading repo...")
    chunks, files, truncated = load_chunks(repo, max_chunks)
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=api_key)
    # Unique naam: ek user ka data doosre ke data se mix na ho
    store = Chroma(collection_name=f"repo-{uuid.uuid4().hex}",
                   embedding_function=embeddings)
    try:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start:start + BATCH_SIZE]
            done = start / len(chunks)
            progress(done, f"Embedding chunks {start + 1}-{start + len(batch)} of {len(chunks)}")
            with_retry(
                lambda: store.add_documents(batch),
                lambda s: progress(done, f"Rate limit hit, waiting {s}s..."),
            )
    except Exception:
        store.delete_collection()
        raise
    progress(1.0, "Done")
    return store, {"files": files, "chunks": len(chunks), "truncated": truncated}
