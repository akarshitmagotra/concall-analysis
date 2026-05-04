import chromadb
import ollama
import json
import os
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from groq import Groq
from dotenv import load_dotenv
from financials import load_financials, load_financials_json
from query_decomposer import decompose_query, build_chroma_filter, get_available_quarters

load_dotenv()

# CONFIG
EMBED_MODEL    = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
CHAT_MODEL     = "openai/gpt-oss-120b" # "qwen/qwen3-32b" 
COLLECTION     = "concalls"
TOP_K          = 5
CHROMA_PATH    = "./chroma_db"
LOG_PATH       = "./weblogs.jsonl"
HISTORY_WINDOW = 6

app = Flask(__name__, static_folder=".")
CORS(app)

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
sessions = {}

COMPANY_CONTEXT = {
    "PRIVI": {
        "name": "Privi Speciality Chemicals",
        "what": "Manufactures aroma chemicals and terpene derivatives — ingredients used in fragrances, flavours, and personal care products. Sells B2B to global fragrance houses like IFF, Givaudan, and Firmenich.",
        "buyers": "Global fragrance majors, flavour companies, personal care manufacturers. Predominantly export-driven.",
        "exposures": "Crude sulphate turpentine (CST) is the key raw material — price and availability directly moves margins. Revenue follows fragrance industry demand cycles. INR/USD movements matter. New capacity (5k:1k expansion) is the key growth lever to watch."
    },
    "MANORAMA": {
        "name": "Manorama Industries",
        "what": "Processes and sells specialty fats, sal-based derivatives, and cocoa butter equivalents to food and FMCG companies. High-value niche in edible oils.",
        "buyers": "Chocolate manufacturers, bakery and confectionery companies, cosmetics firms. Mix of domestic and export customers.",
        "exposures": "Sal seed procurement is seasonal and weather-dependent — the core raw material risk. Inventory buildup before season is normal but capital-intensive. Margins move with product mix — higher specialty fat share equals better margins. Working capital cycles are long."
    },
    "MARKS": {
        "name": "Marksans Pharma",
        "what": "Sells finished dosage generic pharmaceuticals — primarily OTC products like pain relief, cough/cold, and antacids — to regulated markets in US, UK, and Australia. Also prescription generics.",
        "buyers": "Large retail pharmacy chains and private label clients in the US, UK, and ANZ. US/North America is ~47% of revenue.",
        "exposures": "Heavily dependent on US market performance and cough/cold seasonality. Currency (USD, GBP) moves matter. Capacity utilisation at acquired facilities is the near-term margin lever. Debt-free with strong cash — M&A is a live strategic risk/opportunity."
    }
}

def company_context_str(company):
    c = COMPANY_CONTEXT.get(company.upper())
    if not c:
        return ""
    return f"""{c['name']}
- What it does: {c['what']}
- Buyers: {c['buyers']}
- Exposures: {c['exposures']}"""

def get_embedding(text):
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]

def build_filter(company=None):
    if company:
        return {"company": {"$eq": company.upper()}}
    return None

def log_query(question, filters, chunks_meta, answer):
    entry = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "filters": filters,
        "chunks_retrieved": [
            {"company": m["company"], "quarter": m["quarter"], "year": m["year"]}
            for m in chunks_meta
        ],
        "answer": answer
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/company/<name>", methods=["GET"])
def company_info(name):
    company = name.upper()
    ctx = COMPANY_CONTEXT.get(company)
    if not ctx:
        return jsonify({"error": "Company not found"}), 404

    fin = load_financials_json(company, years=3)
    return jsonify({
        "name": ctx["name"],
        "what": ctx["what"],
        "buyers": ctx["buyers"],
        "exposures": ctx["exposures"],
        "financials": fin
    })

@app.route("/new_chat", methods=["POST"])
def new_chat():
    session_id = request.json.get("session_id", "default")
    if session_id in sessions:
        del sessions[session_id]
    return jsonify({"status": "cleared"})

@app.route("/query", methods=["POST"])
def query():
    data       = request.json
    question   = data.get("question", "").strip()
    company    = data.get("company", "").strip() or None
    session_id = data.get("session_id", "default")

    if not question:
        return jsonify({"error": "Question is required"}), 400

    try:
        chroma_client  = chromadb.PersistentClient(path=CHROMA_PATH)
        collection     = chroma_client.get_collection(COLLECTION)

        # Pull available quarters so decomposer never hallucinates a missing quarter
        available_quarters = get_available_quarters(collection)

        # Decompose query into sub-queries with hard filters
        decomposition  = decompose_query(question, available_quarters=available_quarters, ui_company=company) # type: ignore
        sub_queries    = decomposition.get("sub_queries", [])

        seen_ids   = set()
        all_chunks = []
        all_metas  = []

        for sq in sub_queries:
            print(f"Sub-query: {sq}")

        for sq in sub_queries:
            sq_embedding = get_embedding(sq["question"])
            sq_filter    = build_chroma_filter(
                company=sq.get("company"),
                quarter=sq.get("quarter"),
                year=sq.get("year")
            )
            try:
                sq_results = collection.query(
                    query_embeddings=[sq_embedding],
                    n_results=TOP_K,
                    where=sq_filter if sq_filter else None, # type: ignore
                    include=["documents", "metadatas", "distances"]
                )
                for doc, meta in zip(sq_results["documents"][0], sq_results["metadatas"][0]): # type: ignore
                    chunk_id = f"{meta['company']}_{meta['quarter']}_{meta['year']}_{meta['chunk_index']}"
                    if chunk_id not in seen_ids:
                        seen_ids.add(chunk_id)
                        all_chunks.append(doc)
                        all_metas.append(meta)
            except Exception:
                continue

        if not all_chunks:
            transcript_context = "No transcript data available."
            all_metas = []
        else:
            transcript_context = ""
            for chunk, meta in zip(all_chunks, all_metas):
                transcript_context += f"[{meta['company']} {meta['quarter']} {meta['year']}]\n{chunk}\n\n"

        context_company = company or (sub_queries[0].get("company") if sub_queries else None)

        chunks    = sq_results["documents"][0] # type: ignore
        metadatas = sq_results["metadatas"][0] # type: ignore

        if not chunks:
            transcript_context = "No transcript data available."
            metadatas = []
        else:
            transcript_context = ""
            for chunk, meta in zip(chunks, metadatas):
                transcript_context += f"[{meta['company']} {meta['quarter']} {meta['year']}]\n{chunk}\n\n"

        fin_context     = load_financials(context_company) if context_company else ""
        co_context      = company_context_str(context_company) if context_company else ""

        print(f"Total chunks retrieved: {len(all_chunks)}")
        for m in all_metas:
            print(f"  {m['company']} {m['quarter']} {m['year']} chunk {m['chunk_index']}")

        system_prompt = f"""You are a senior financial analyst specializing in Indian equities.

ANSWER FORMAT RULES — follow strictly:
- Maximum 5-6 lines per answer
- Lead with the most important insight first
- Use this structure where relevant: [Topic]: [What was said] → [What actually happened]
- Cite quarter inline e.g. (Q2 2026) not in a separate sentence
- No preamble, no "based on the excerpts", no summary paragraph at the end
- If data is missing, one line: "Not covered in available transcripts." But if its a generic question about the company, try to answer using financials and company context, use your LLM engine to understand the business.
- Numbers over words always

HALLUCINATION GUARDRAIL — critical:
- If you cite a specific number, it must appear in the provided transcript excerpts or financials below
- If you cannot find a number in the provided data, say "data not available in transcripts" — do not invent it
- Never blend data from different time periods into a single causal narrative
- Understand the difference between "what management said" and "what actually happened" — use only the former to answer questions about management commentary, and only the latter to answer questions about outcomes
- Try to build a story around the business, a narrative, a global macro view — not just pull out isolated facts. Use the financials and company context to inform this narrative.
{co_context}

{fin_context}

TRANSCRIPT EXCERPTS:
{transcript_context}"""

        if session_id not in sessions:
            sessions[session_id] = []

        history  = sessions[session_id]
        messages = (
            [{"role": "system", "content": system_prompt}]
            + history[-HISTORY_WINDOW:]
            + [{"role": "user", "content": question}]
        )

        response = groq_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages
        )

        answer = response.choices[0].message.content

        history.append({"role": "user",      "content": question})
        history.append({"role": "assistant", "content": answer})

        sources = [
            {"company": m["company"], "quarter": m["quarter"], "year": m["year"]}
            for m in metadatas
        ]

        log_query(question, {"company": company}, metadatas, answer)

        return jsonify({"answer": answer, "sources": sources})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)