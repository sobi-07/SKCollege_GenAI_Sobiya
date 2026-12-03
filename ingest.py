import os
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def extract_pdf_pages(pdf_path: str) -> list[Document]:
    reader = PdfReader(pdf_path)
    pages: list[Document] = []
    filename = os.path.basename(pdf_path)

    for page_idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(
                Document(
                    page_content=text,
                    metadata={"source": filename, "page": page_idx + 1},
                )
            )

    return pages


def build_vectorstore(pdf_path: str, index_dir: str = "faiss_index") -> FAISS:
    pages = extract_pdf_pages(pdf_path)
    if not pages:
        raise ValueError(
            "No extractable text found in this PDF. Please use a text-based insurance policy PDF."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=180,
    )
    chunks = splitter.split_documents(pages)

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_dir)
    return vectorstore


def load_vectorstore(index_dir: str = "faiss_index") -> FAISS | None:
    if not Path(index_dir).exists():
        return None
    embeddings = get_embeddings()
    return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)


if __name__ == "__main__":
    sample_pdf = Path("sample_docs/sample_policy.pdf")
    if sample_pdf.exists():
        vs = build_vectorstore(str(sample_pdf))
        print(f"Indexed '{sample_pdf}' -> {vs.index.ntotal} vectors saved in 'faiss_index/'.")
    else:
        print(f"Place a text-based PDF at '{sample_pdf}' or upload one directly in Streamlit.")