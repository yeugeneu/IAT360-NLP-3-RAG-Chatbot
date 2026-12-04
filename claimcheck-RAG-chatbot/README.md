# ClaimCheck: Financial Fact-Checking RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot designed to verify financial claims and answer questions using SEC 10-K filings.

## Prerequisites

- **Python:** 3.10 or higher


## Project Structure

```text
claimcheck-RAG-chatbot/
├── app.py               # Web interface entry point (Gradio or Streamlit)
├── rag_pipeline.py      # Retrieval, metadata filtering, and LLM generation
├── requirements.txt     # Python dependencies
└── README.md            # Setup and deployment instructions
```

## Local Setup & Installation

### 1. Get the Project Files
Clone the repository (or unzip the submitted project folder) and navigate into the directory:

```bash
git clone https://github.com/yeugeneu/IAT360-NLP-3-RAG-Chatbot.git
cd IAT360-NLP-3-RAG-Chatbot/claimcheck-RAG-chatbot
```

### 2. Create and Activate a Virtual Environment
**Mac / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Chatbot Locally

Start the application from the project root:

```bash
python app.py
```

Once the models finish loading, open the local URL printed in your terminal (by default: `http://127.0.0.1:7860).

## Stopping the application

Press **CMD+C** (Windows: **Ctrl+C**) to stop. 

If you wish to exit the Python venv:
```bash
deactivate
```

## Notes for First-Time Run

- **Initial Model Download:** On the first launch, the embedding model (`all-MiniLM-L6-v2`) and LLM weights will download automatically from Hugging Face. This may take a few minutes depending on your internet connection; subsequent runs will load from your local cache.
- **Stopping the Server:** Press `Ctrl + C` in the terminal to shut down the app, then run `deactivate` to exit the virtual environment.
