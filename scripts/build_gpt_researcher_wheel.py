"""Repack the official GPT Researcher wheel for the gateway's web-only use."""

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from textwrap import indent
from urllib.request import urlopen


UPSTREAM_VERSION = "0.17.0"
LOCAL_VERSION = "0.17.0+llmgateway.1"
UPSTREAM_NAME = f"gpt_researcher-{UPSTREAM_VERSION}-py3-none-any.whl"
UPSTREAM_URL = (
    "https://files.pythonhosted.org/packages/f4/14/"
    "c04d3bff4057d8dbddd3bc28f930c0cc41800a05bdeb4f174dff187d1389/"
    f"{UPSTREAM_NAME}"
)
UPSTREAM_SHA256 = "01a230e487b24c36810fedf6f02555fb410cc6f46a1288c9940a42333ca2be7c"
DESTINATION = Path(__file__).resolve().parents[1] / "vendor"

DOCUMENT_LOADERS = """from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    UnstructuredCSVLoader,
UnstructuredEPubLoader,
    UnstructuredExcelLoader,
    UnstructuredMarkdownLoader,
    UnstructuredPowerPointLoader,
    UnstructuredWordDocumentLoader
)
from langchain_community.document_loaders import BSHTMLLoader
"""
ONLINE_DOCUMENT_LOADERS = """from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    UnstructuredCSVLoader,
    UnstructuredExcelLoader,
    UnstructuredMarkdownLoader,
    UnstructuredPowerPointLoader,
    UnstructuredWordDocumentLoader
)
"""
# LangChain's own EmbeddingsFilter imports langchain-community both for the similarity
# function and while filtering, so the wheel carries an equivalent one.
EMBEDDINGS_FILTER = '''def cosine_similarity(x, y) -> np.ndarray:
    """Return row-wise cosine similarity; zero vectors score 0."""
    if len(x) == 0 or len(y) == 0:
        return np.array([])
    x, y = np.array(x), np.array(y)
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"Embedding widths differ: {x.shape} and {y.shape}")
    with np.errstate(divide="ignore", invalid="ignore"):
        similarity = np.dot(x, y.T) / np.outer(np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1))
    similarity[np.isnan(similarity) | np.isinf(similarity)] = 0.0
    return similarity


class EmbeddingsFilter(BaseDocumentCompressor):
    """Keep the documents closest to the query, best first."""

    embeddings: Embeddings
    similarity_threshold: float
    k: int = 20

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def compress_documents(self, documents, query, callbacks=None):
        embedded_documents = self.embeddings.embed_documents([doc.page_content for doc in documents])
        similarity = cosine_similarity([self.embeddings.embed_query(query)], embedded_documents)[0]
        closest = np.argsort(similarity)[::-1][: self.k]
        return [documents[i] for i in closest if similarity[i] > self.similarity_threshold]


'''
LOAD_DOCUMENT = "    async def _load_document(self, file_path: str, file_extension: str) -> list:\n"

# langchain-community is deprecated and warns on import. The PDF scraper reads files
# with PyMuPDF directly; local-document loaders, which the gateway never calls, import
# the package only when used. Each fragment must occur exactly once in the upstream file.
SOURCE_PATCHES = {
    "scraper/pymupdf/pymupdf.py": (
        ("import tempfile\n", "import tempfile\nimport threading\n"),
        (
            "from langchain_community.document_loaders import PyMuPDFLoader\n",
            '''
import pymupdf

# PyMuPDF is not thread safe, and pages are scraped from a thread pool.
_PYMUPDF_LOCK = threading.Lock()


def _read_pdf(path: str) -> tuple[str, str]:
    """Return the text of all pages and the document title."""
    with _PYMUPDF_LOCK, open(os.path.expanduser(path), "rb") as file, pymupdf.open(file) as doc:
        if doc.is_encrypted:
            doc.authenticate(None)
        content = "\\n".join(page.get_text().strip() for page in doc)
        return content, (doc.metadata.get("title") or "").strip()
''',
        ),
        ("function uses PyMuPDFLoader to load", "function uses PyMuPDF to load"),
        ("(PyMuPDFLoader.load() can raise", "(PyMuPDF can raise"),
        (
            """                    loader = PyMuPDFLoader(temp_filename)
                    doc = loader.load()
""",
            "                    content, title = _read_pdf(temp_filename)\n",
        ),
        (
            """                loader = PyMuPDFLoader(self.link)
                doc = loader.load()

            # Extract the content, image (if any), and title from the document.
            image = []
            # Retrieve content from ALL pages to ensure PDFs with cover pages pass validation.
            content = "\\n".join(page.page_content for page in doc)
            title = doc[0].metadata.get("title", "") if doc else ""
            return content, image, title
""",
            """                content, title = _read_pdf(self.link)

            return content, [], title
""",
        ),
    ),
    "scraper/browser/processing/scrape_skills.py": (
        (
            "from langchain_community.document_loaders import PyMuPDFLoader\n"
            "from langchain_community.retrievers import ArxivRetriever\n\n\n",
            "",
        ),
        (
            "    loader = PyMuPDFLoader(url)\n",
            "    from langchain_community.document_loaders import PyMuPDFLoader\n\n    loader = PyMuPDFLoader(url)\n",
        ),
        (
            "    retriever = ArxivRetriever(",
            "    from langchain_community.retrievers import ArxivRetriever\n\n    retriever = ArxivRetriever(",
        ),
    ),
    "vector_store/vector_store.py": (
        (
            "from langchain_community.vectorstores import VectorStore\n",
            "from langchain_core.vectorstores import VectorStore\n",
        ),
    ),
    "context/compression.py": (
        ("from typing import Optional\n\n", "from typing import Optional\n\nimport numpy as np\n"),
        ("    EmbeddingsFilter,\n", ""),
        (
            "from langchain_core.documents import Document\n",
            "from langchain_core.documents import BaseDocumentCompressor, Document\n"
            "from langchain_core.embeddings import Embeddings\n",
        ),
        (
            "from langchain_text_splitters import RecursiveCharacterTextSplitter\n",
            "from langchain_text_splitters import RecursiveCharacterTextSplitter\nfrom pydantic import ConfigDict\n",
        ),
        ("class VectorstoreCompressor:\n", EMBEDDINGS_FILTER + "class VectorstoreCompressor:\n"),
    ),
    "document/document.py": (
        (DOCUMENT_LOADERS, ""),
        (LOAD_DOCUMENT, LOAD_DOCUMENT + indent(DOCUMENT_LOADERS, " " * 8) + "\n"),
    ),
    "document/online_document.py": (
        (ONLINE_DOCUMENT_LOADERS, ""),
        (LOAD_DOCUMENT, LOAD_DOCUMENT + indent(ONLINE_DOCUMENT_LOADERS, " " * 8) + "\n"),
    ),
}


def patch_sources(package: Path) -> None:
    for name, replacements in SOURCE_PATCHES.items():
        path = package / name
        text = path.read_text(encoding="utf-8")
        for old, new in replacements:
            if text.count(old) != 1:
                raise ValueError(f"Unexpected GPT Researcher upstream source: {name}")
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        upstream = root / UPSTREAM_NAME
        with urlopen(UPSTREAM_URL, timeout=30) as response:
            package = response.read()
        if hashlib.sha256(package).hexdigest() != UPSTREAM_SHA256:
            raise ValueError("Unexpected GPT Researcher upstream wheel checksum")
        upstream.write_bytes(package)
        subprocess.run([sys.executable, "-m", "wheel", "unpack", str(upstream)], cwd=root, check=True)

        unpacked = root / f"gpt_researcher-{UPSTREAM_VERSION}"
        dist_info = unpacked / f"gpt_researcher-{UPSTREAM_VERSION}.dist-info"
        metadata = dist_info / "METADATA"
        text = metadata.read_text(encoding="utf-8")
        requirement = "Requires-Dist: unstructured (>=0.17.2)\n"
        if text.count(requirement) != 1 or text.count(f"Version: {UPSTREAM_VERSION}\n") != 1:
            raise ValueError("Unexpected GPT Researcher upstream wheel metadata")
        metadata.write_text(
            text.replace(f"Version: {UPSTREAM_VERSION}\n", f"Version: {LOCAL_VERSION}\n", 1).replace(
                requirement, 'Provides-Extra: documents\nRequires-Dist: unstructured (>=0.17.2) ; extra == "documents"\n'
            ),
            encoding="utf-8",
        )
        patch_sources(unpacked / "gpt_researcher")
        dist_info.rename(unpacked / f"gpt_researcher-{LOCAL_VERSION}.dist-info")
        DESTINATION.mkdir(exist_ok=True)
        subprocess.run(
            [sys.executable, "-m", "wheel", "pack", str(unpacked), "--dest-dir", str(DESTINATION)],
            check=True,
            env={**os.environ, "SOURCE_DATE_EPOCH": "1700000000"},
        )


if __name__ == "__main__":
    main()
