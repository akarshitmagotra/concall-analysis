import chromadb
import ollama
import argparse

# CONFIG



EMBED_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
CHAT_MODEL  = "ministral-3:8b"   # change to your actual ollama model name
COLLECTION  = "concalls"
TOP_K       = 5                   # number of chunks to retrieve

CHROMA_PATH = "./chroma_db"


def get_embedding(text):
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]


def build_filter(company=None, quarter=None, year=None):
    conditions = []
    if company:
        conditions.append({"company": {"$eq": company.upper()}})
    if quarter:
        conditions.append({"quarter": {"$eq": quarter.upper()}})
    if year:
        conditions.append({"year": {"$eq": str(year)}})

    if len(conditions) == 0:
        return None
    elif len(conditions) == 1:
        return conditions[0]
    else:
        return {"$and": conditions}


def query(question, company=None, quarter=None, year=None):
    client     = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(COLLECTION)

    embedding  = get_embedding(question)
    where      = build_filter(company, quarter, year)

    results = collection.query(
        query_embeddings=[embedding],
        n_results=TOP_K,
        where=where if where else None,
        include=["documents", "metadatas", "distances"]
    )

    chunks    = results["documents"][0]
    metadatas = results["metadatas"][0]

    if not chunks:
        print("No relevant chunks found.")
        return

    # Build context for LLM
    context = ""
    for i, (chunk, meta) in enumerate(zip(chunks, metadatas)):
        context += f"[{meta['company']} {meta['quarter']} {meta['year']}]\n{chunk}\n\n"

    prompt = f"""You are a financial analyst assistant. Answer the question using only the concall transcript excerpts below.
Be specific. Cite the company and quarter when referencing information.
If the answer is not in the excerpts, say so clearly.

EXCERPTS:
{context}

QUESTION: {question}

ANSWER:"""

    print("\nRetrieved chunks from:")
    for meta in metadatas:
        print(f"  {meta['company']} {meta['quarter']} {meta['year']} (chunk {meta['chunk_index']})")

    print("\nGenerating answer...\n")

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    print("=" * 60)
    print(response["message"]["content"])
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Query concall transcripts using RAG")
    parser.add_argument("question",           type=str,           help="Your question")
    parser.add_argument("--company",  "-c",   type=str,           help="Filter by company e.g. HDFC")
    parser.add_argument("--quarter",  "-q",   type=str,           help="Filter by quarter e.g. Q2")
    parser.add_argument("--year",     "-y",   type=str,           help="Filter by year e.g. 2024")
    args = parser.parse_args()

    query(
        question=args.question,
        company=args.company,
        quarter=args.quarter,
        year=args.year
    )


if __name__ == "__main__":
    main()