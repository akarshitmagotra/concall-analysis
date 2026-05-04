import os
import re
import chromadb
import ollama
import pdfplumber
from pathlib import Path
from section_detector import detect_section_type, has_numbers

# CONFIG
EMBED_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"

COLLECTION_NAME = "concalls"
CHUNK_SIZE = 220        # words per chunk
CHUNK_OVERLAP = 50      # word overlap between chunks
PDF_DIR = "/home/pasha/code/Concall_analysis/conalls"  


confirm = input("This will wipe and re-ingest all data. Type YES to continue: ")
if confirm != "YES":
    print("Aborted.")
    exit()


def parse_filename(filename):
    pattern = r"^(.+)_(Q[1-4])_(\d{4})\.pdf$"
    match   = re.match(pattern, filename, re.IGNORECASE)
    if not match:
        raise ValueError(
            f"Filename '{filename}' doesn't match expected format: COMPANY_Q#_YEAR.pdf\n"
            f"Example: PRIVI_Q2_2026.pdf"
        )
    company, quarter, year = match.groups()
    return company.upper(), quarter.upper(), year


def extract_text_from_pdf(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        end   = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def get_embedding(text):
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]


def ingest_pdfs(pdf_dir=PDF_DIR):
    confirm = input("This will wipe and re-ingest all data. Type YES to continue: ")
    if confirm != "YES":
        print("Aborted.")
        return

    client = chromadb.PersistentClient(path="./chroma_db")

    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"Cleared existing '{COLLECTION_NAME}' collection")
    except:
        pass

    collection  = client.create_collection(COLLECTION_NAME)
    print(f"Created collection: {COLLECTION_NAME}\n")

    pdf_files = list(Path(pdf_dir).glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {pdf_dir}")
        return

    total_chunks = 0

    for pdf_path in pdf_files:
        filename = pdf_path.name
        print(f"Processing: {filename}")

        try:
            company, quarter, year = parse_filename(filename)
        except ValueError as e:
            print(f"  Skipping — {e}\n")
            continue

        print(f"  Company: {company} | Quarter: {quarter} | Year: {year}")

        text = extract_text_from_pdf(pdf_path)
        if not text:
            print(f"  Warning: No text extracted, skipping\n")
            continue

        chunks = chunk_text(text)
        print(f"  Chunks created: {len(chunks)}")

        for i, chunk in enumerate(chunks):
            embedding    = get_embedding(chunk)
            doc_id       = f"{company}_{quarter}_{year}_chunk_{i}"
            section_type = detect_section_type(chunk)
            contains_num = has_numbers(chunk)

            collection.add(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{
                    "company":       company,
                    "quarter":       quarter,
                    "year":          year,
                    "chunk_index":   i,
                    "source_file":   filename,
                    "section_type":  section_type,
                    "has_numbers":   contains_num
                }]
            )
            total_chunks += 1

        print(f"  Ingested successfully\n")

    print(f"Done. Total chunks ingested: {total_chunks}")
    print(f"Vector DB saved at: ./chroma_db")


if __name__ == "__main__":
    ingest_pdfs()


    