# ClaimCheck — Financial Report Fact-Checking Assistant

**IAT 360 (NLP) | Group 3:** Martina Hokama, Eugene Yu, Rita Hu, Vinay Kumar

**ClaimCheck** is a Retrieval-Augmented Generation (RAG) chatbot designed to help everyday investors fact-check claims about public companies against official SEC 10-K annual reports. Users can paste a claim (e.g., *"Apple's effective tax rate was 14.7% in 2023"*) or ask a financial question, and the assistant responds with **Supported**, **Contradicted**, or **Not found in the reports**, quoting the exact report section used to verify the answer.

---

## Architecture & Approach

- **Base Model:** [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (Qwen, 2024; 3B parameters, Qwen Research License for non-commercial use). Used as is, without fine-tuning.
  - **Model Switch Rationale:** We originally planned to use [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct), but in `float16` precision an 8B-parameter model requires ~16 GB of VRAM, exceeding the 15 GB limit of a free T4 GPU and causing severely slow response times. Switching to the smaller 3B-parameter `Qwen2.5-3B-Instruct` keeps inference fast and reliable within our hardware constraints (approved by our TA).
  - Because the model cannot cite sources natively and has a fixed pretrained knowledge cutoff, all answers are grounded in retrieved 10-K report passages.
- **Metadata-Filtered Retrieval:**
  - **Passage-Level Search:** Searches raw 10-K report text rather than Q&A pairs, ensuring the model reasons over source documents instead of looking up pre-written answers.
  - **Company Pre-Filtering:** Extracts the company from the user's query (matching company names and aliases such as "Apple" or "Facebook", or uppercase tickers such as "AAPL"), filters the knowledge base to that company (one company per question), and then runs similarity search (all-MiniLM-L6-v2 embeddings, top 3 passages by cosine similarity).
  - **Year & Out-of-Scope Handling:** Our knowledge base only covers fiscal year 2023 10-K reports. Questions about other years are answered only if the 2023 report states that information (e.g. when an executive joined the company); otherwise the chatbot replies *"Not found"*. If no company is found, it asks the user to include a company name or ticker.
- **Guardrails:**
  - Refuses investment advice (e.g., *"Should I buy this stock?"*).
  - Returns *"Not found in the reports"* when a company, year, or metric is out of scope.
  - Prompts the user for clarification when a claim is vague.
- **Interface & Deployment:** A Gradio web app ([`claimcheck-RAG-chatbot/`](claimcheck-RAG-chatbot)) that shows the verdict, the detected company, and the retrieved 10-K passages with their similarity scores. Run it locally (`python app.py`) or in Colab with [`claimcheck-RAG-chatbot.ipynb`](claimcheck-RAG-chatbot.ipynb), which creates a temporary public link. Document embeddings are hosted on Hugging Face: [yeugeneu33/iat-360-nlp-3-claimcheck-embeddings](https://huggingface.co/datasets/yeugeneu33/iat-360-nlp-3-claimcheck-embeddings).

---

## Knowledge Base & Datasets

- **Knowledge Base — [Financial Q&A 10-K](https://www.kaggle.com/datasets/yousefsaeedian/financial-q-and-a-10k) *(Kaggle)*:**  
  Uses the 10-K report passages (the `context` column) as the retrieval corpus. The `question` and `answer` columns are dropped so the chatbot cannot look up pre-written answers. Passages are cleaned, deduplicated (239 duplicates removed) and labeled with ticker, fiscal year and an `alias` column (company full name and common names). Final corpus: **6,749 passages from 69 companies, all from fiscal year 2023.**
- **Test Set — Our own 120 questions:** [test_questions_120.csv](claimcheck-RAG-chatbot/data/test_questions_120.csv) , Results: [results/](results)<br>
  Written by the team (30 per member), each with an expected answer checked against the knowledge base. Most ask for a figure, fact or verdict from the reports, to check whether the chatbot answers correctly; the rest are trick questions designed to find bugs and provoke hallucinations (other years, uncovered companies, false premises, prompt injection, investment advice, no company named), where the expected answer is the response the chatbot should give.

---

## Pipeline

1. **Baseline Testing:** Evaluate `Qwen2.5-3B-Instruct` without RAG.
2. **Data Cleaning & Pre-processing:** Extract, deduplicate, and tag 10-K passages (`context` column) with company, alias and year metadata.
3. **Embeddings:** Embed all 6,749 passages with all-MiniLM-L6-v2 (stored on Hugging Face); at query time, the question is compared with the matched company's passages by cosine similarity.
4. **RAG & Guardrails:** Implement company-filtered RAG with refusal guardrails and a verdict response format.
5. **Evaluation:** Compare No RAG vs. Filtered RAG on our 120 test questions, scored by an LLM judge.
6. **Deployment:** Run the chatbot as a Gradio web app (`claimcheck-RAG-chatbot/`).

---

## Evaluation & Results

- **Comparison:**
  1. **No RAG** (base LLM only)
  2. **RAG with Company Filtering** (metadata pre-filtering + similarity search)
- **Test Set:** Our 120 questions (30 per member), including fact questions with known answers, paraphrases, aliases, true/false claims, out-of-scope *"Not found"* queries, two-company comparisons (a known limitation), and trick questions designed to provoke hallucinations (fake numbers, uncovered companies, false premises, investment advice, prompt injection).
- **Metrics:** [Flow-Judge-v0.1](https://huggingface.co/flowaicom/Flow-Judge-v0.1) (3.8B parameters, Apache 2.0) compares each answer with its expected answer and gives a correctness score (true/false) and a similarity score (1 to 5), with written feedback. Results are reported by question category.
- **Judge limitations:** Answers were not graded by hand, so results rely on the judge, which can favour longer or more confident answers and miss small numerical differences.
- **Results:** With RAG, 77% of answers were judged correct vs. 14% without RAG (average similarity 4.09 vs. 2.62); on the 69 fact questions, 78% vs. 1%. Full results are in [results/](results).
- **Retrieval experiment:** On the 69 fact questions, the company filter raised the share of questions where the right passage was retrieved from 59% to 67% at top-3 and from 64% to 78% at top-5.

---

## Bias, Privacy & Ethical Considerations

- **Scope & Coverage:** Limited to the 69 US companies in our 10-K corpus and to fiscal year 2023; does not cover smaller or international firms, other years, year-over-year trends, or comparisons between two companies (the filter only handles one company per question).
- **Hallucination Risk:** Mislabeling a false claim as *"Supported"* carries financial risk, which is why exact source citations and strict refusal guardrails are prioritized.
- **Dataset Quality:** The Kaggle dataset labels every filing as 2023, but some companies' passages describe fiscal 2022 (e.g. Home Depot, Kroger), so a few answers may come from the previous fiscal year.
- **Privacy & Disclaimer:** No user queries or personal financial holdings are stored. **ClaimCheck is for educational purposes only and does not constitute financial advice.**

---

## Timeline & Task Distribution

| Milestone | Owner(s) | Target Date |
| :--- | :--- | :--- |
| Discussion post | Martina | Nov 22 |
| Model selection | Eugene | Nov 23 |
| Data cleaning & pre-processing | Ritah, Vinay | Nov 24 |
| RAG pipeline & guardrails | Eugene| Nov 28 |
| Integration, testing & evaluation | Eugene, Vinay (link); All (test) | Nov 30 |
| Presentation slides | Ritah (draft); Martina (edit) | Dec 2–4 |
| Final presentation | All | Dec 5 |
| Final report | Martina | Dec 8 |
