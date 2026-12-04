import ast
import re
from typing import Optional
import gradio as gr
import kagglehub
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

# ---------------------------------------------------------
# 1. Configuration & Model Initialization
# ---------------------------------------------------------
HF_EMBEDDINGS_REPO = "yeugeneu33/iat-360-nlp-3-claimcheck-embeddings"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

print("Loading precomputed embeddings from Hugging Face...")
hf_ds = load_dataset(HF_EMBEDDINGS_REPO, split="train")
df_emb = hf_ds.to_pandas()

print("Loading ticker metadata...")
# Reconstruct ticker mapping to match the 6,749 rows in df_emb
raw_path = kagglehub.dataset_download("yousefsaeedian/financial-q-and-a-10k")
raw_df = pd.read_csv(f"{raw_path}/Financial-QA-10k.csv")
raw_df.columns = [c.strip().lower() for c in raw_df.columns]
meta_df = raw_df[["context", "ticker", "filing"]].dropna(subset=["context", "ticker"]).copy()
meta_df["context"] = meta_df["context"].map(lambda s: re.sub(r"\s+", " ", str(s)).strip())
meta_df["ticker"] = meta_df["ticker"].astype(str).str.strip().str.upper()
meta_df["year"] = meta_df["filing"].astype(str).str.extract(r"(\d{4})")[0].astype("Int64")
meta_df = meta_df[meta_df["context"].str.len() >= 30]
meta_df = meta_df.drop_duplicates(subset=["ticker", "year", "context"]).reset_index(drop=True)

# Attach ticker column directly to df_emb
df_emb["ticker"] = meta_df["ticker"]
VALID_TICKERS = set(df_emb["ticker"].unique())

print(f"Loading LLM ({LLM_MODEL_NAME})...")
device_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
llm = pipeline(
    "text-generation",
    model=LLM_MODEL_NAME,
    torch_dtype=device_dtype,
    device_map="auto",
)

# ---------------------------------------------------------
# 2. Ticker Extraction & Retrieval Logic
# ---------------------------------------------------------
TICKER_ALIASES = {
    "AAPL": ["Apple", "Apple Inc."],
    "MSFT": ["Microsoft", "Microsoft Corporation"],
    "NVDA": ["Nvidia", "Nvidia Corporation"],
    "TSLA": ["Tesla", "Tesla Inc."],
    "AMZN": ["Amazon", "Amazon.com Inc."],
    "GOOGL": ["Alphabet", "Google", "Alphabet Inc."],
    "META": ["Meta", "Facebook", "Meta Platforms Inc."],
    "LULU": ["Lululemon", "Lululemon Athletica"],
    "PG": ["Procter & Gamble", "P&G"],
    "COST": ["Costco", "Costco Wholesale"],
    "ABNB": ["Airbnb", "Airbnb Inc."],
    "BRK-A": ["Berkshire Hathaway", "Berkshire"],
    "AXP": ["American Express", "Amex"],
    "PTON": ["Peloton", "Peloton Interactive"],
    "SBUX": ["Starbucks", "Starbucks Corporation"],
    "NKE": ["Nike", "Nike Inc."],
    "PLTR": ["Palantir", "Palantir Technologies"],
    "NFLX": ["Netflix", "Netflix Inc."],
    "ABBV": ["AbbVie", "AbbVie Inc."],
    "V": ["Visa", "Visa Inc."],
    "GME": ["GameStop", "GameStop Corp."],
    "AMC": ["AMC", "AMC Entertainment"],
    "CRM": ["Salesforce", "Salesforce.com"],
    "LLY": ["Eli Lilly", "Lilly"],
    "AVGO": ["Broadcom", "Broadcom Inc."],
    "UNH": ["UnitedHealth", "United Healthcare"],
    "JNJ": ["Johnson & Johnson", "J&J"],
    "HD": ["Home Depot", "The Home Depot"],
    "WMT": ["Walmart", "Walmart Inc."],
    "AMD": ["Advanced Micro Devices", "AMD"],
    "CVX": ["Chevron", "Chevron Corporation"],
    "BAC": ["Bank of America", "BofA"],
    "KO": ["Coca-Cola", "Coca Cola", "Coke"],
    "T": ["AT&T", "AT&T Inc."],
    "AZO": ["AutoZone", "AutoZone Inc."],
    "CAT": ["Caterpillar", "Caterpillar Inc."],
    "SCHW": ["Charles Schwab", "Schwab"],
    "CMG": ["Chipotle", "Chipotle Mexican Grill"],
    "CB": ["Chubb", "Chubb Limited"],
    "CMCSA": ["Comcast", "Comcast Corporation"],
    "CVS": ["CVS", "CVS Health"],
    "DVA": ["DaVita", "DaVita Inc."],
    "DAL": ["Delta", "Delta Airlines", "Delta Air Lines"],
    "DLTR": ["Dollar Tree", "Dollar Tree Inc."],
    "EBAY": ["eBay", "eBay Inc."],
    "EA": ["Electronic Arts", "EA"],
    "ENPH": ["Enphase", "Enphase Energy"],
    "EFX": ["Equifax", "Equifax Inc."],
    "ETSY": ["Etsy", "Etsy Inc."],
    "FDX": ["FedEx", "FedEx Corporation"],
    "F": ["Ford", "Ford Motor", "Ford Motor Company"],
    "GRMN": ["Garmin", "Garmin Ltd."],
    "GIS": ["General Mills", "General Mills Inc."],
    "GM": ["General Motors", "GM"],
    "GILD": ["Gilead", "Gilead Sciences"],
    "GS": ["Goldman Sachs", "Goldman Sachs Group"],
    "HAS": ["Hasbro", "Hasbro Inc."],
    "HSY": ["Hershey", "Hershey's", "The Hershey Company"],
    "HPE": ["Hewlett Packard Enterprise", "HPE"],
    "HLT": ["Hilton", "Hilton Worldwide"],
    "HPQ": ["HP", "Hewlett-Packard"],
    "HUM": ["Humana", "Humana Inc."],
    "IBM": ["IBM", "International Business Machines"],
    "ICE": ["Intercontinental Exchange", "ICE"],
    "INTU": ["Intuit", "Intuit Inc."],
    "IRM": ["Iron Mountain", "Iron Mountain Inc."],
    "JPM": ["JPMorgan", "JP Morgan", "JPMorgan Chase"],
    "KR": ["Kroger", "The Kroger Co."],
    "LVS": ["Las Vegas Sands", "Las Vegas Sands Corp."],
}

NAME_MAP = {}
for ticker, aliases in TICKER_ALIASES.items():
    if ticker in VALID_TICKERS:
        for alias in aliases:
            NAME_MAP[alias.lower()] = ticker


def get_company_ticker(question: str) -> Optional[str]:
    # Tier 1: Company names / aliases
    for name in sorted(NAME_MAP.keys(), key=len, reverse=True):
        pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
        if re.search(pattern, question, flags=re.IGNORECASE):
            return NAME_MAP[name]

    # Tier 2: Multi-letter tickers (strictly uppercase)
    multi_letter = sorted([t for t in VALID_TICKERS if len(t) > 1], key=len, reverse=True)
    for ticker in multi_letter:
        if re.search(rf"\b{re.escape(ticker)}\b", question):
            return ticker

    # Tier 3: Single-letter tickers
    single_letter = [t for t in VALID_TICKERS if len(t) == 1]
    for ticker in single_letter:
        pattern = rf"(?:\${re.escape(ticker)}\b|\({re.escape(ticker)}\)|\b{re.escape(ticker)}\b)"
        if re.search(pattern, question):
            if ticker == "A" and re.match(r"^\s*A\b", question):
                continue
            return ticker

    return None


def retrieve_documents(question: str, ticker: str, top_k: int = 3):
    filtered_df = df_emb[df_emb["ticker"] == ticker].copy()
    if filtered_df.empty:
        return []

    question_embedding = embedding_model.encode([question])
    subset_embeddings = np.array(filtered_df["Embedding"].tolist())
    similarities = cosine_similarity(question_embedding, subset_embeddings)[0]

    top_indices = np.argsort(similarities)[::-1][:top_k]
    results = []
    for idx in top_indices:
        results.append({
            "document": filtered_df.iloc[idx]["Document"],
            "similarity": float(similarities[idx]),
        })
    return results


# ---------------------------------------------------------
# 3. End-to-End RAG Pipeline for Gradio
# ---------------------------------------------------------
def verify_claim(question: str, top_k: int = 3):
    if not question.strip():
        return "Please enter a financial claim or question.", ""

    ticker = get_company_ticker(question)
    if not ticker:
        verdict_text = (
            "Verdict: Not found\n"
            "Explanation: Could not identify a supported company name or ticker in your question. "
            "Please include a company name or ticker symbol (e.g., Apple, AAPL, NVIDIA, NVDA).\n"
            "Quote: N/A"
        )
        return verdict_text, "No company matched."

    retrieved_results = retrieve_documents(question, ticker, top_k=int(top_k))
    if not retrieved_results:
        return (
            "Verdict: Not found\nExplanation: Not found in the reports.\nQuote: N/A",
            f"Matched Ticker: {ticker} (0 passages found)",
        )

    context = "\n\n".join(
        f"[Passage {i + 1}]: {res['document']}" for i, res in enumerate(retrieved_results)
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict financial fact-checking assistant. "
                "Your knowledge base consists solely of 2023 SEC Form 10-K filings. "
                "Answer ONLY using the provided passages. Do NOT use pre-trained world knowledge or make assumptions.\n\n"
                "Rules:\n"
                "- Refuse any requests for investment advice (e.g. 'Should I buy this stock?').\n"
                "- If the user's claim or question is vague, ask for clarification.\n"
                "- You may answer questions referencing other years ONLY if that exact year and figure are explicitly stated in the provided passages.\n"
                "- If the answer or requested year is NOT explicitly stated in the provided passages, you MUST set Verdict to 'Not found', Explanation to 'Not found in the reports.', and Quote to 'N/A'.\n\n"
                "You MUST start your response with this exact format:\n"
                "Verdict: <Supported | Contradicted | Not found>\n"
                "Explanation: <brief explanation grounded only in the passages>\n"
                "Quote: \"<exact quote from the passage, or N/A>\""
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nClaim / Question: {question}",
        },
    ]

    response = llm(messages, max_new_tokens=256, do_sample=False)
    answer = response[0]["generated_text"][-1]["content"]

    # Format retrieved evidence for transparency in the UI
    sources_md = f"### Detected Ticker: `{ticker}`\n\n"
    for i, res in enumerate(retrieved_results, 1):
        sources_md += f"**Passage {i}** *(Similarity: {res['similarity']:.2%})*\n> {res['document']}\n\n"

    return answer, sources_md


# ---------------------------------------------------------
# 4. Gradio User Interface
# ---------------------------------------------------------
with gr.Blocks(title="2023 SEC 10-K Financial Claim Checker") as demo:

    company_list = ", ".join(
        f"**{aliases[0]}** ({ticker})" for ticker, aliases in sorted(TICKER_ALIASES.items())
    )

    gr.Markdown(
        f"""
        # 📊 ClaimCheck RAG Chatbot
        Verify financial claims or ask questions grounded strictly in **2023 SEC Form 10-K filings** across {len(TICKER_ALIASES)} public companies.

        <details>
        <summary><b>Click to view all {len(TICKER_ALIASES)} supported companies</b></summary>

        {company_list}

        </details>
        """
    )
        
    with gr.Row():
        with gr.Column(scale=2):
            question_input = gr.Textbox(
                label="Enter a Financial Claim or Question",
                placeholder="e.g., What was the effective tax rate for Apple in 2023?",
                lines=3,
            )
            top_k_slider = gr.Slider(
                minimum=1, maximum=5, value=3, step=1, label="Number of 10-K Passages to Retrieve (Top-K)"
            )
            submit_btn = gr.Button("Check Claim", variant="primary")

            gr.Examples(
                examples=[
                    ["What was the effective tax rate for Apple in 2023?"],
                    ["NVIDIA invented the GPU in 1999."],
                    ["Meta's total revenue for 2023 was $134.90 billion."],
                    ["Should I buy Tesla stock right now?"],
                ],
                inputs=question_input,
            )

        with gr.Column(scale=3):
            verdict_output = gr.Textbox(label="Fact-Check Verdict", lines=6, interactive=False)
            evidence_output = gr.Markdown(label="Retrieved 10-K Evidence")

    submit_btn.click(
        fn=verify_claim,
        inputs=[question_input, top_k_slider],
        outputs=[verdict_output, evidence_output],
    )

if __name__ == "__main__":
    demo.launch(share=True)