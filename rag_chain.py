import os
import time
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

# Load .env from the project directory
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

PRIMARY_MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "openai/gpt-oss-120b"


def get_llm(model_name: str = PRIMARY_MODEL) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "Missing GROQ_API_KEY in .env. "
            "Add your key from Groq Console."
        )

    return ChatGroq(
        model=model_name,
        temperature=0.2,
        max_tokens=2048,
        groq_api_key=api_key,
    )


def invoke_with_retry(llm, prompt, max_attempts=3):
    for attempt in range(max_attempts):
        try:
            return llm.invoke(prompt)

        except Exception as e:
            error = str(e).lower()
            is_transient = (
                "503" in error
                or "unavailable" in error
                or "429" in error
                or "rate_limit" in error
                or "timeout" in error
            )

            if is_transient and attempt < max_attempts - 1:
                wait_time = 3 * (attempt + 1)
                time.sleep(wait_time)
            else:
                raise


def _format_excerpts(docs, max_chars_per_doc: int = 750) -> str:
    blocks = []

    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "policy.pdf")
        page = doc.metadata.get("page", "?")
        snippet = (doc.page_content or "").strip()
        if len(snippet) > max_chars_per_doc:
            snippet = snippet[:max_chars_per_doc].rstrip() + "..."

        blocks.append(
            f"[Excerpt {i} | File: {source} | Page: {page}]\n"
            f"{snippet}"
        )

    return "\n\n---\n\n".join(blocks)


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            else:
                parts.append(str(item))

        return "\n".join(parts)

    return str(content)


def _run_llm_with_fallback(prompt: str) -> str:
    llm = get_llm(PRIMARY_MODEL)
    try:
        response = invoke_with_retry(llm, prompt)
        text = _extract_text(response.content).strip()
        if text:
            return text
    except Exception:
        pass

    fallback_llm = get_llm(FALLBACK_MODEL)
    fallback_response = invoke_with_retry(fallback_llm, prompt)
    return _extract_text(fallback_response.content).strip()


def answer_policy_question(
    vectorstore: FAISS, question: str, k: int = 4
) -> dict:
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k}
    )

    docs = retriever.invoke(question)
    context = _format_excerpts(docs)

    prompt = f"""You are PolicyMate AI, an insurance policy assistant.
Answer strictly using ONLY the policy excerpts below.
- Highlight coverage limits, waiting periods, sub-limits,
  conditions, and exclusions when relevant.
- If the excerpts do not contain the answer, say so.
- Cite exact page numbers.

Policy Excerpts:
{context}

Question:
{question}
"""

    answer_text = _run_llm_with_fallback(prompt)

    sources = []
    seen = set()

    for doc in docs:
        src = doc.metadata.get("source", "policy.pdf")
        page = doc.metadata.get("page", "?")
        key = (src, page)

        if key not in seen:
            seen.add(key)
            sources.append({
                "source": src,
                "page": page,
                "snippet": doc.page_content.strip(),
            })

    return {
        "answer": answer_text,
        "sources": sources
    }


def summarize_policy(vectorstore: FAISS, k: int = 6) -> str:
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k}
    )

    docs = retriever.invoke(
        "coverage benefits sum insured waiting period "
        "exclusions claim settlement conditions"
    )

    context = _format_excerpts(docs)

    prompt = f"""Summarize this insurance policy clearly
for an everyday reader using ONLY the excerpts below.

Use concise bullet points under these sections:
- Coverage & Key Benefits
- Waiting Periods & Key Conditions
- Exclusions & Limitations
- Claim & Important Notes (only if mentioned)

Policy Excerpts:
{context}
"""

    return _run_llm_with_fallback(prompt)


def analyze_policy_details(vectorstore: FAISS, k: int = 6) -> str:
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k}
    )

    docs = retriever.invoke(
        "coverage benefits sum insured limits sub-limits "
        "waiting period conditions eligibility"
    )

    context = _format_excerpts(docs)

    prompt = f"""Perform a structured Smart Policy Analysis of this
insurance policy using ONLY the excerpts below.
Cite page numbers from the excerpts where available. Format clearly
with these sections:
- Covered Benefits & Scope
- Sum Insured, Limits & Sub-Limits
- Waiting Periods & Key Conditions
- Important Policy Terms

Policy Excerpts:
{context}
"""

    return _run_llm_with_fallback(prompt)


def compare_policies(
    primary_vectorstore: FAISS,
    primary_name: str,
    secondary_vectorstore: FAISS,
    secondary_name: str,
    k: int = 4,
) -> str:
    query = (
        "coverage benefits sum insured limits sub-limits waiting period "
        "exclusions deductibles claim settlement conditions"
    )

    docs_a = primary_vectorstore.as_retriever(search_kwargs={"k": k}).invoke(query)
    docs_b = secondary_vectorstore.as_retriever(search_kwargs={"k": k}).invoke(query)

    context_a = _format_excerpts(docs_a, max_chars_per_doc=550)
    context_b = _format_excerpts(docs_b, max_chars_per_doc=550)

    prompt = f"""Compare Policy A and Policy B side by side using ONLY each policy's own excerpts below.
Rules:
- Read {primary_name} strictly from Policy A Excerpts, and {secondary_name} strictly from Policy B Excerpts.
- Never write "Same as Policy A", "Same as Policy B", "Same coverage details as above", or copy Policy A's text into Policy B. State what is explicitly written for that policy, or write "Not specified in excerpt".
- Do not use `<br>` tags inside Markdown table cells; separate points with semicolons.
- Include page numbers from that policy's excerpts where available.

Format your response with:
1. A Markdown comparison table with columns `Feature | {primary_name} | {secondary_name}` covering:
  - Coverage & Key Benefits
  - Sum Insured / Limits & Sub-Limits
  - Waiting Periods & Eligibility
  - Key Exclusions & Limitations
  - Claim Rules & Conditions
2. A short **Key Differences & Takeaways** bullet list.

Policy A ({primary_name}) Excerpts:
{context_a}

---

Policy B ({secondary_name}) Excerpts:
{context_b}
"""

    return _run_llm_with_fallback(prompt)


def detect_risks_and_exclusions(vectorstore: FAISS, k: int = 6) -> str:
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k}
    )

    docs = retriever.invoke(
        "exclusions limitations waiting period sub-limits co-payment "
        "deductible rejection grounds not covered conditions"
    )

    context = _format_excerpts(docs)

    prompt = f"""Analyze this insurance policy strictly for risks, exclusions, limitations, and claim pitfalls using ONLY the excerpts below.
Do not guess or invent details; state "Not specified in excerpt" when missing.
Cite page numbers from the excerpts where available.

Format your response clearly with these sections:
- Major Exclusions & Non-Covered Items
- Waiting Periods, Sub-Limits & Cost-Sharing (Co-pay / Deductible)
- Claim Rejection & Condition Risks
- Practical Precautions for the Policyholder

Policy Excerpts:
{context}
"""

    return _run_llm_with_fallback(prompt)