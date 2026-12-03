import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request , File, UploadFile
from pydantic import BaseModel, Field

from app.rag.service import RAGService
from app.ingestion.loaders import SUPPORTED_EXTENSIONS

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag_service = RAGService()
    yield


app = FastAPI(
    title="Research Insight Assistant API",
    description="Ask questions about your indexed research PDFs.",
    version="1.0.0",
    lifespan=lifespan,
)

# In api.py, add after line 22 (after app = FastAPI(...))
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows Streamlit domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)


class CreateConversationRequest(BaseModel):
    title: str = Field(default="New conversation", max_length=100)


class Source(BaseModel):
    file: str
    page: str
    chunk_id: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/conversations")
def list_conversations(request: Request):
    return request.app.state.rag_service.list_conversations()


@app.post("/conversations")
def create_conversation(
    payload: CreateConversationRequest,
    request: Request,
):
    service = request.app.state.rag_service
    conversation_id = str(uuid.uuid4())
    service.create_conversation(conversation_id)

    if payload.title != "New conversation":
        service.conversation_store.update_title(
            conversation_id, payload.title
        )

    return {
        "id": conversation_id,
        "title": payload.title,
    }


@app.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: str,
    request: Request,
):
    service = request.app.state.rag_service

    if not service.conversation_store.get_conversation(conversation_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        )

    messages = service.get_conversation_messages(conversation_id)

    for message in messages:
        message["sources"] = json.loads(
            message.get("sources") or "[]"
        )

    return messages


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest, request: Request):
    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be blank.",
        )

    service = request.app.state.rag_service

    if not service.conversation_store.get_conversation(
        payload.session_id
    ):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found. Create it first.",
        )

    try:
        result = service.ask(
            question=question,
            session_id=payload.session_id,
        )
    except Exception as exc:
        print(f"RAG request failed: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Failed to generate an answer.",
        ) from exc

    sources = []
    seen = set()

    for doc in result.get("documents", []):
        file_name = Path(
            doc.metadata.get(
                "source",
                doc.metadata.get("source_path", "Unknown"),
            )
        ).name

        page = str(
            doc.metadata.get(
                "page_label",
                doc.metadata.get("page", "Unknown"),
            )
        )

        chunk_id = doc.metadata.get("chunk_id", doc.metadata.get("id", ""))

        if (file_name, page) not in seen:
            seen.add((file_name, page))
            sources.append(Source(file=file_name, page=page, chunk_id=chunk_id))

    return AskResponse(
        answer=result["answer"],
        sources=sources,
    )


MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 20 MB

# MIME types for supported extensions (extension -> allowed MIME prefixes)
ALLOWED_MIME_PREFIXES = {
    ".pdf": ["application/pdf"],
    ".docx": ["application/vnd.openxmlformats-officedocument.wordprocessingml.document"],
    ".md": ["text/markdown", "text/plain", "text/x-markdown"],
    ".txt": ["text/plain"],
    ".xlsx": ["application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"],
    ".csv": ["text/csv", "text/plain", "application/csv"],
    ".pptx": ["application/vnd.openxmlformats-officedocument.presentationml.presentation"],
}

# For magic detection (file command-style MIME)
MAGIC_MIME_MAP = {
    ".pdf": ["application/pdf"],
    ".docx": ["application/zip", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"],  # docx is zip-based
    ".md": ["text/plain", "text/markdown"],
    ".txt": ["text/plain"],
    ".xlsx": ["application/zip", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"],
    ".csv": ["text/plain", "text/csv"],
    ".pptx": ["application/zip", "application/vnd.openxmlformats-officedocument.presentationml.presentation"],
}


@app.post("/upload")
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    content = bytearray()

    try:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break

            content.extend(chunk)

            if len(content) > MAX_UPLOAD_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="File must be 20 MB or smaller.",
                )

        # Validate MIME type using python-magic
        try:
            import magic
            mime = magic.Magic(mime=True)
            detected_mime = mime.from_buffer(bytes(content))
        except Exception:
            # Fallback: basic extension-based validation if magic not available
            detected_mime = None

        # Check if detected MIME matches expected for this extension
        if detected_mime:
            expected_mimes = MAGIC_MIME_MAP.get(ext, [])
            if expected_mimes and not any(detected_mime.startswith(m) for m in expected_mimes):
                raise HTTPException(
                    status_code=400,
                    detail=f"File content does not match extension {ext}. Detected: {detected_mime}",
                )

        service = request.app.state.rag_service
        upload_dir = Path(service.data_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)

        # Keep existing files safe by generating a unique filename.
        original_name = Path(file.filename).name
        destination = upload_dir / original_name

        if destination.exists():
            destination = upload_dir / (
                f"{destination.stem}_{uuid.uuid4().hex[:8]}{ext}"
            )

        destination.write_bytes(content)

        try:
            service.sync_index()
        except Exception as exc:
            print(f"File indexing failed: {exc}")
            raise HTTPException(
                status_code=500,
                detail="Upload succeeded, but file indexing failed.",
            ) from exc

        return {
            "message": f"File uploaded and indexed successfully.",
            "filename": destination.name,
        }

    finally:
        await file.close()


@app.get("/documents")
def list_documents(request: Request):
    service = request.app.state.rag_service
    return service.list_documents()


@app.delete("/documents")
def delete_document(filename: str, request: Request):
    service = request.app.state.rag_service

    try:
        return service.delete_document(filename)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        print(f"Document deletion failed: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Failed to delete the document and synchronize the index.",
        ) from exc
