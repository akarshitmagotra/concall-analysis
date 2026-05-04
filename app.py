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
CHAT_MODEL     = "llama-3.3-70b-versatile"
COLLECTION     = "concalls"
TOP_K          = 5
CHROMA_PATH    = "./chroma_db"
LOG_PATH       = "./weblogs.jsonl"
DEBUG_LOG_PATH = "./debug_logs.jsonl"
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
    c = COMPANY_CONTEXT.get(company.upper() if company else "")
    if not c:
        return ""
    return f"""{c['name']}
- What it does: {c['what']}
- Buyers: {c['buyers']}
- Exposures: {c['exposures']}"""


def get_embedding(text):
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]


def enrich_followup(question: str, history: list) -> str:
    """
    If the question is a short follow-up (under 8 words, no company/quarter mentioned),
    prepend the previous user question for context before decomposition.
    """
    words = question.strip().split()
    if len(words) <= 8 and history:
        # Find last user message
        for msg in reversed(history):
            if msg["role"] == "user":
                return f"Context from previous question: '{msg['content']}'\nFollow-up question: {question}"
    return question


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


def log_debug(question, enriched_question, decomposition, system_prompt, messages, answer):
    """Logs everything that goes into the LLM for a given query."""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "original_question": question,
        "enriched_question": enriched_question,
        "decomposition": decomposition,
        "system_prompt": system_prompt,
        "full_messages": messages,
        "answer": answer
    }
    with open(DEBUG_LOG_PATH, "a") as f:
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
        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection    = chroma_client.get_collection(COLLECTION)

        # Session history
        if session_id not in sessions:
            sessions[session_id] = []
        history = sessions[session_id]

        # Fix 1: Enrich follow-up queries with prior context
        enriched_question = enrich_followup(question, history)

        # Available quarters for decomposer
        available_quarters = get_available_quarters(collection)

        # Decompose into sub-queries with hard filters
        decomposition = decompose_query(
            enriched_question,
            available_quarters=available_quarters,
            ui_company=company
        )
        sub_queries = decomposition.get("sub_queries", [])

        # Retrieve chunks per sub-query
        seen_ids   = set()
        all_chunks = []
        all_metas  = []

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
                    where=sq_filter if sq_filter else None,
                    include=["documents", "metadatas", "distances"]
                )
                for doc, meta in zip(sq_results["documents"][0], sq_results["metadatas"][0]):
                    chunk_id = f"{meta['company']}_{meta['quarter']}_{meta['year']}_{meta['chunk_index']}"
                    if chunk_id not in seen_ids:
                        seen_ids.add(chunk_id)
                        all_chunks.append(doc)
                        all_metas.append(meta)
            except Exception:
                continue

        if not all_chunks:
            transcript_context = "No transcript data available."
        else:
            transcript_context = ""
            for chunk, meta in zip(all_chunks, all_metas):
                transcript_context += f"[{meta['company']} {meta['quarter']} {meta['year']}]\n{chunk}\n\n"

        context_company = company or (sub_queries[0].get("company") if sub_queries else None)
        fin_context     = load_financials(context_company) if context_company else ""
        co_context      = company_context_str(context_company) if context_company else ""

        system_prompt = f"""You are a senior financial analyst specializing in Indian equities.

ANSWER FORMAT RULES — follow strictly:
- Maximum 5-6 lines per answer
- Lead with the most important insight first
- Use this structure where relevant: [Topic]: [What was said] → [What actually happened]
- Cite quarter inline e.g. (Q2 2026) not in a separate sentence
- No preamble, no "based on the excerpts", no summary paragraph at the end
- If data is missing, one line: "Not covered in available transcripts."
- Numbers over words always

HALLUCINATION GUARDRAIL — critical:
- If you cite a specific number, it must appear in the provided transcript excerpts or financials below
- If you cannot find a number in the provided data, say "data not available in transcripts" — do not invent it. But do use your reasoning to understand a business question, dont always keep bluriting out "data not available in transcripts" for every question. Use the data you have to reason about the question and provide insights, even if you dont have the exact number. The key is to be insightful and helpful, not just to regurgitate numbers.
- Never blend data from different time periods into a single causal narrative

TEMPORAL CONTEXT:
- Concalls are ordered chronologically. Q1 is Apr-Jun, Q2 is Jul-Sep, Q3 is Oct-Dec, Q4 is Jan-Mar
- FY26 = April 2025 to March 2026. Q1 FY26 = Apr-Jun 2025, Q2 FY26 = Jul-Sep 2025 etc.
- When comparing quarters, respect chronological order and note direction of change

{co_context}

{fin_context}

TRANSCRIPT EXCERPTS:
{transcript_context}"""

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

        # Update history
        history.append({"role": "user",      "content": question})
        history.append({"role": "assistant", "content": answer})

        sources = [
            {"company": m["company"], "quarter": m["quarter"], "year": m["year"]}
            for m in all_metas
        ]

        # Standard log
        log_query(question, {"company": company}, all_metas, answer)

        # Debug log — everything that went into the LLM
        log_debug(question, enriched_question, decomposition, system_prompt, messages, answer)

        return jsonify({"answer": answer, "sources": sources})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)