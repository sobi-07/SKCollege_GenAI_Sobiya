# 🛡️ PolicyMate AI

PolicyMate AI is an intelligent, RAG-powered (Retrieval-Augmented Generation) insurance policy assistant built with **Streamlit**, **FAISS**, and **Groq AI**. It helps policyholders, advisors, and analysts quickly understand complex insurance documents, uncover hidden exclusions, compare policies side-by-side, and export structured PDF reports.

## ✨ Key Features

- **📄 Instant Policy Indexing:** Upload any insurance policy PDF and build a local vector search index using FAISS. Persistent metadata (`faiss_meta.json`) ensures your active document name is remembered across sessions.
- **💬 Dedicated Policy Q&A Chat:** Ask natural-language questions about coverage limits, waiting periods, claim procedures, and policy terms with persistent chat history (`chat_history.json`).
- **🔍 Smart Policy Analysis:** Generates a structured breakdown of covered benefits, sub-limits, waiting periods, and key policy conditions.
- **⚠️ Risk & Exclusion Detector:** Automatically scans the policy for non-covered items, waiting period traps, co-pay/deductible clauses, and potential claim rejection risks.
- **⚖️ Side-by-Side Policy Comparison:** Upload a second policy PDF to compare coverage, limits, and exclusions against your active policy.
- **📑 Page-Wise Evidence Viewer:** Inspect exact source citations and extracted policy snippets grouped by page number for complete transparency.
- **📥 Downloadable PDF Reports:** Export a formatted `.pdf` report containing the Policy Summary, Smart Policy Analysis, Risk & Exclusion Detector findings, and full Q&A history.
- **🎨 Clean Stone & Sage UI:** Features an elevated 3D card layout with both Light Mode and Dark Mode support.

## 🗂️ Project Structure

```text
SKCollege_GenAI_YourName/
├── app.py                 # Main Streamlit application, UI styling, state & PDF report builder
├── ingest.py              # PDF text extraction, chunking, and FAISS vectorstore management
├── rag_chain.py           # Groq LLM chains for Q&A, summaries, analysis, risk detection & comparison
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── screenshots/           # App screenshots for documentation
├── faiss_index/           # Saved primary FAISS vector index (auto-generated)
├── faiss_index_compare/   # Saved secondary FAISS index for comparisons (auto-generated)
├── faiss_meta.json        # Persisted active document filename (auto-generated)
└── chat_history.json      # Persisted chat sessions (auto-generated)
```

## 🚀 Getting Started

### 1. Prerequisites
- Python **3.10+**
- A **Groq API Key** (get one at [console.groq.com](https://console.groq.com))

### 2. Installation
Clone the repository and install the required packages:

```bash
git clone https://github.com/sobi-07/SKCollege_GenAI_Sobiya.git
cd SKCollege_GenAI_Sobiya
pip install -r requirements.txt
```

*(If installing manually, ensure you have `streamlit`, `faiss-cpu`, `langchain`, `langchain-community`, `langchain-groq`, `pypdf`, `sentence-transformers`, `fpdf2`, and `python-dotenv` installed.)*

### 3. Environment Setup
Create a `.env` file in the root directory and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the Application
```bash
python -m streamlit run app.py
```

Open your browser at `http://localhost:8501`.

## 📖 How to Use

1. **Upload & Index:** In the left sidebar under **Policy Workspace**, upload your insurance policy PDF and click **Process & Build Index**.
2. **Generate Overview & Insights:**
   - Click **Generate Policy Summary** in the sidebar to create an executive summary.
   - Switch between tabs (**Policy Analysis**, **Risk & Exclusions**, **Policy Comparison**, **Evidence Viewer**, and **Policy Summary**) to run deep-dive analyses.
3. **Ask Questions:** Click **Ask PolicyMate Chat** to ask specific questions about your policy and inspect the cited pages in the **Evidence Viewer** tab.
4. **Export Report:** Navigate to the **Overview** tab and click **Download Report (.pdf)** to save a consolidated PDF report.

## 🧪 Test Questions & Observations

1. **What is the base sum insured and room rent limit?**
   - *Observation:* Accurately extracted the policy's base sum insured amount and room rent cap/sub-limit rules from the indexed clauses.
2. **What are the waiting periods for specific illnesses and pre-existing diseases (PED)?**
   - *Observation:* Returned the applicable initial, specific illness, and PED waiting periods along with rider and condition notes.
3. **Which treatments or conditions are excluded under the policy?**
   - *Observation:* Listed non-covered treatments and exclusions clearly as stated in the policy text.
4. **How do cashless and reimbursement claims work, and what are the timelines?**
   - *Observation:* Summarized pre-authorization windows for cashless admissions and post-discharge submission deadlines for reimbursements.
5. **Does the policy include sum insured restoration or ambulance cover?**
   - *Observation:* Retrieved the relevant restoration and ambulance clauses and displayed supporting page/excerpt references.
6. **How does the active policy compare with a second uploaded policy PDF?**
   - *Observation:* Indexed the secondary document and produced a side-by-side comparison of coverage, limits, and exclusions.
7. **What happens if I ask a question outside the uploaded policy (e.g., an unrelated benefit not mentioned in the PDF)?**
   - *Observation:* Stayed grounded in the retrieved excerpts rather than inventing policy terms.

## 📸 Screenshots

Place your screenshots inside `screenshots/` and update the links below:

- **Main Dashboard:** `![PolicyMate AI Dashboard](screenshots/dashboard.png)
- **Ask PolicyMate Chat:** `![Ask PolicyMate Chat](screenshots/chat.png)`
- **Smart Policy Analysis & Risk Detector:** `![Policy Analysis and Risks](screenshots/analysis_risks.png)`
- **Page-Wise Evidence Viewer:** `![Evidence Viewer](screenshots/evidence.png)`

## 🎥 Demo Video

- **Google Drive Link:** `<Paste your "Anyone with the link can view" Google Drive video link here>`

## 🛠️ Tech Stack

- **Frontend & UI:** Streamlit (Custom CSS with Stone & Muted Sage-Slate 3D Theme)
- **LLM Inference:** Groq AI
- **Vector Store & Embeddings:** FAISS + HuggingFace / Sentence-Transformers
- **PDF Parsing & Export:** PyPDF & FPDF2

## 🤖 AI-Use Disclosure

AI tools were used during development to assist with code structuring, UI styling, PDF report formatting, debugging, and documentation drafting, with all outputs reviewed, tested, and verified before submission.

## GitHub Link

https://github.com/sobi-07/SKCollege_GenAI_Sobiya.git

## Google Drive Link

https://drive.google.com/file/d/1BTPpu6Z-Wb-nw82vRHFrlCIeJ9WV6bEX/view?usp=sharing