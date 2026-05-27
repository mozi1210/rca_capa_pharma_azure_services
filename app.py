import os
import json

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import AzureOpenAI

import rag

load_dotenv()

st.set_page_config(page_title="BMR Batch Dashboard", layout="wide")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select page", ["Data Summary", "RCA CAPA"])


def _make_llm_client() -> AzureOpenAI:
    endpoint = os.getenv("AZURE_OPENAI_LLM_ENDPOINT", "")
    api_key = os.getenv("AZURE_OPENAI_LLM_KEY", "")
    api_version = os.getenv("AZURE_OPENAI_LLM_API_VERSION", "2024-02-01")
    if not endpoint or not api_key:
        raise RuntimeError("Missing Azure OpenAI LLM endpoint or key.")
    return AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)


def show_data_summary():
    st.title("📊 Batch Data Dashboard — Metformin HCl 500mg Tablets")
    st.subheader("Batch Manufacturing Records — FBD Drying Data")

    bmr_data = pd.DataFrame({
        "Batch": ["MTF-B001", "MTF-B002", "MTF-B003"],
        "Inlet Temp Final (°C)": [60.0, 60.0, 58.0],
        "LOD Final (%)": [1.4, 1.6, 2.6],
        "Hardness avg (kP)": [12.0, 12.1, "N/A"],
        "Dissolution 45min (%)": [87.5, 85.2, "N/A"],
        "Status": ["✅ APPROVED", "✅ APPROVED", "❌ HOLD — OOS"]
    })

    styled = bmr_data.style.apply(
        lambda row: ["background-color: #ffcccc" if "HOLD" in str(v) else "" for v in row],
        axis=1,
    )
    st.dataframe(styled, use_container_width=True)

    st.subheader("APQR Statistical Summary — 12 Batches (2024)")
    apqr_summary = pd.DataFrame({
        "Parameter": [
            "FBD Inlet Temp (°C)",
            "Loss on Drying (%)",
            "Compression Hardness (kP)",
            "Dissolution at 45 min (%)"
        ],
        "Min": [59.5, 1.3, 11.7, 82.1],
        "Max": [61.0, 1.9, 12.5, 89.0],
        "Mean": [60.2, 1.57, 12.07, 85.9],
        "Std Dev": [0.38, 0.17, 0.24, 1.93],
        "Spec": ["55–65°C", "≤ 2.0%", "10–14 kP", "≥ 80%"],
        "Trend": ["✅ Stable", "✅ Stable", "✅ Stable", "⚠️ Monitor"]
    })
    st.dataframe(apqr_summary, use_container_width=True)


def show_rca_capa():
    st.title("🧠 RCA-CAPA Copilot — Batch MTF-B003")

    deviation_context = """
Batch: MTF-B003 | Deviation: DEV-2025-042
Parameter: Loss on Drying (LOD) — Final value 2.6% (Limit: ≤ 2.0%)
Observation: FBD inlet temperature dropped to 57-59°C (target 60°C).
Airflow dropped to 775-782 CFM (target 800 CFM).
Granulation endpoint ampere was 14.8A (near upper limit of 15A).
Operator noted wetter-than-usual granules but did not escalate.
Prior deviation DEV-2024-031: similar LOD near-limit event in B-2024-10.
CAPA-2024-011 was raised for FBD airflow — marked closed after 4 batches.
"""

    sop_context = """
SOP-MFG-OSD-001 Section 6.3: LOD must be ≤ 2.0% before proceeding.
Values > 2.0% require additional drying and QA notification.
FBD target inlet temp: 60°C (range 55–65°C). Airflow target: 800 CFM.
"""

    llm_deployment = os.getenv("AZURE_OPENAI_LLM_DEPLOYMENT", "gpt-4o")
    embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002")

    if st.button("Build RAG corpus (embed local JSON docs)"):
        try:
            out = rag.build_corpus(embedding_deployment)
            st.success(f"Built RAG corpus: {out}")
        except Exception as exc:
            st.error(f"Failed to build RAG corpus: {exc}")

    # Render RAG checkbox outside the generate button so it persists across reruns
    use_rag = False
    if os.path.exists("rag_corpus.json"):
        use_rag = st.checkbox("Use RAG retrieval for context", value=False)

    if st.button("🔍 Generate RCA & CAPA", type="primary"):
        try:
            client = _make_llm_client()
        except RuntimeError as exc:
            st.error(str(exc))
            return

        rag_context = ""
        if use_rag:
            try:
                retrieved = rag.retrieve(deviation_context, embedding_deployment, top_k=3)
                rag_context = "\n\n" + "\n---\n".join(
                    [f"Source: {doc['id']}\n{doc['text']}" for doc in retrieved]
                )
                st.info("Retrieved context appended to the prompt.")
            except Exception as exc:
                st.warning(f"RAG retrieval failed: {exc}")

        prompt = f"""
You are a pharmaceutical quality expert. Analyze the following deviation and generate a structured RCA and CAPA report.

DEVIATION DETAILS:
{deviation_context}

RELEVANT SOP:
{sop_context}
{rag_context}

Return a JSON with:
1. event_summary (2-3 sentences)
2. probable_root_causes (list of 3, each with: cause, category [Man/Machine/Method/Material/Environment], confidence_pct, evidence)
3. capa_actions (list of 4, each with: type [Corrective/Preventive], action, owner, timeline, sop_reference)
"""

        try:
            response = client.chat.completions.create(
                model=llm_deployment,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            result = json.loads(response.choices[0].message.content)
        except Exception as exc:
            st.error(f"AI request failed: {exc}")
            return

        st.subheader("📋 Event Summary")
        st.info(result.get("event_summary", ""))

        st.subheader("🔎 Probable Root Causes")
        for i, rc in enumerate(result.get("probable_root_causes", []), 1):
            with st.expander(
                f"RC-{i}: {rc.get('cause', '')} | {rc.get('category', '')} | {rc.get('confidence_pct', '')}% confidence"
            ):
                st.write(f"**Evidence:** {rc.get('evidence', '')}")

        st.subheader("✅ CAPA Actions")
        capa_df = pd.DataFrame(result.get("capa_actions", []))
        st.dataframe(capa_df, use_container_width=True)


if page == "Data Summary":
    show_data_summary()
elif page == "RCA CAPA":
    show_rca_capa()
