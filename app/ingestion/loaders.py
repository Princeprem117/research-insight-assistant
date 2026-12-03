from pathlib import Path
from typing import Type

from langchain_community.document_loaders import (
    PyPDFLoader,
    DirectoryLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredMarkdownLoader,
    UnstructuredExcelLoader,
    UnstructuredCSVLoader,
    UnstructuredPowerPointLoader,
)
from langchain_core.documents import Document

# Extension -> (LoaderClass, kwargs)
LOADER_REGISTRY: dict[str, tuple[Type, dict]] = {
    ".pdf": (PyPDFLoader, {}),
    ".docx": (UnstructuredWordDocumentLoader, {}),
    ".md": (UnstructuredMarkdownLoader, {}),
    ".txt": (TextLoader, {"encoding": "utf-8"}),
    ".xlsx": (UnstructuredExcelLoader, {"mode": "elements"}),
    ".csv": (UnstructuredCSVLoader, {"mode": "elements"}),
    ".pptx": (UnstructuredPowerPointLoader, {"mode": "elements"}),
}

SUPPORTED_EXTENSIONS = frozenset(LOADER_REGISTRY.keys())


def _excel_elements_to_markdown(documents: list[Document]) -> list[Document]:
    """Convert Unstructured Table elements to markdown tables per sheet."""
    converted: list[Document] = []
    for doc in documents:
        if doc.metadata.get("category") == "Table" and "text_as_html" in doc.metadata:
            # Convert HTML table to markdown (simple heuristic)
            html = doc.metadata["text_as_html"]
            # Basic HTML table -> markdown conversion
            md = _html_table_to_markdown(html)
            converted.append(
                Document(page_content=md, metadata={**doc.metadata, "content_type": "table"})
            )
        else:
            converted.append(doc)
    return converted


def _html_table_to_markdown(html: str) -> str:
    """Very lightweight HTML table -> markdown conversion."""
    from html.parser import HTMLParser

    class TableParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows: list[list[str]] = []
            self.current_row: list[str] = []
            self.current_cell: list[str] = []
            self.in_td = False
            self.in_th = False

        def handle_starttag(self, tag, attrs):
            if tag in ("td", "th"):
                self.current_cell = []
                if tag == "th":
                    self.in_th = True
                else:
                    self.in_td = True

        def handle_endtag(self, tag):
            if tag in ("td", "th"):
                cell_text = "".join(self.current_cell).strip()
                self.current_row.append(cell_text)
                self.in_td = False
                self.in_th = False
            elif tag == "tr":
                if self.current_row:
                    self.rows.append(self.current_row)
                    self.current_row = []

        def handle_data(self, data):
            if self.in_td or self.in_th:
                self.current_cell.append(data)

    parser = TableParser()
    parser.feed(html)
    parser.close()

    if not parser.rows:
        return html  # fallback

    # Build markdown table
    header = parser.rows[0]
    sep = ["---"] * len(header)
    body = parser.rows[1:]

    lines = [" | ".join(header), " | ".join(sep)]
    for row in body:
        # Pad row if shorter
        row = row + [""] * (len(header) - len(row))
        lines.append(" | ".join(row[: len(header)]))

    return "\n".join(lines)


def load_file(file_path: str | Path) -> list[Document]:
    """Load a single file, dispatching by extension."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension: {ext}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    loader_cls, kwargs = LOADER_REGISTRY[ext]
    loader = loader_cls(str(path), **kwargs)
    documents = loader.load()

    # Post-process spreadsheet table elements to markdown
    if ext in (".xlsx", ".csv"):
        documents = _excel_elements_to_markdown(documents)

    return documents


def load_directory(directory_path: str) -> list[Document]:
    """Load all supported files in a directory."""
    directory = Path(directory_path)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory_path}")

    all_documents: list[Document] = []
    for ext in SUPPORTED_EXTENSIONS:
        loader_cls, kwargs = LOADER_REGISTRY[ext]
        loader = DirectoryLoader(
            path=str(directory),
            glob=f"*{ext}",
            loader_cls=loader_cls,
            loader_kwargs=kwargs,
            show_progress=True,
            silent_errors=False,
        )
        try:
            docs = loader.load()
            if ext in (".xlsx", ".csv"):
                docs = _excel_elements_to_markdown(docs)
            all_documents.extend(docs)
        except Exception:
            # DirectoryLoader with silent_errors=False will raise; we let it propagate
            raise

    if not all_documents:
        raise ValueError(f"No supported documents found in directory: {directory_path}")

    return all_documents