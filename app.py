import json
import os
import time
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models.llms import LLM
from langchain_core.retrievers import BaseRetriever

load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "data" / "regras_embeddings.npz"

EMBEDDING_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash-lite"


def get_api_key() -> Optional[str]:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    key = os.getenv("GEMINI_API_KEY")
    return key.strip() if key else None


def make_genai_client(api_key: str) -> genai.Client:
    is_vertex = api_key.startswith("AQ.")
    return genai.Client(vertexai=is_vertex, api_key=api_key)


def embed_query_with_retry(api_key: str, text: str, model: str = EMBEDDING_MODEL, max_retries: int = 3) -> np.ndarray:
    client = make_genai_client(api_key)
    for attempt in range(max_retries):
        try:
            res = client.models.embed_content(model=model, contents=text)
            vec = np.array(res.embeddings[0].values, dtype=np.float32)
            norm = np.linalg.norm(vec)
            return vec / max(norm, 1e-12)
        except genai_errors.ClientError as e:
            if e.code == 429 and attempt < max_retries - 1:
                time.sleep(10)
            else:
                raise


@st.cache_resource(show_spinner="Carregando base vetorial das Regras do Futebol...")
def load_index():
    data = np.load(INDEX_PATH, allow_pickle=False)
    embeddings = data["embeddings"].astype(np.float32)
    documents = json.loads(str(data["documents"]))
    metadatas = json.loads(str(data["metadatas"]))
    return embeddings, documents, metadatas


class NumpyCosineRetriever(BaseRetriever):
    embeddings: Any
    documents: List[str]
    metadatas: List[dict]
    api_key: str
    k: int = 3

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        q_vec = embed_query_with_retry(self.api_key, query)
        scores = self.embeddings @ q_vec
        top_idx = np.argsort(scores)[::-1][: self.k]
        return [
            Document(page_content=self.documents[i], metadata=self.metadatas[i])
            for i in top_idx
        ]


class GeminiLLM(LLM):
    model: str = LLM_MODEL
    api_key: str
    temperature: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "gemini"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs: Any) -> str:
        client = make_genai_client(self.api_key)
        res = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={"temperature": self.temperature},
        )
        return res.text


RAG_PROMPT = PromptTemplate(
    template=(
        "Você é um árbitro especialista nas Regras Oficiais do Futebol (IFAB / CBF 2023/24). "
        "Responda em português de forma clara, objetiva e didática usando EXCLUSIVAMENTE o contexto fornecido abaixo. "
        "Se a resposta não estiver no contexto, diga claramente que não encontrou essa informação nas regras carregadas.\n\n"
        "Contexto:\n{context}\n\n"
        "Pergunta: {question}\n\n"
        "Resposta:"
    ),
    input_variables=["context", "question"],
)


def build_qa_chain(embeddings, documents, metadatas, api_key: str, k: int) -> RetrievalQA:
    retriever = NumpyCosineRetriever(
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
        api_key=api_key,
        k=k,
    )
    llm = GeminiLLM(model=LLM_MODEL, api_key=api_key, temperature=0.0)
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )


def main():
    st.set_page_config(
        page_title="Agente de Regras de Futebol (RAG)",
        page_icon="⚽",
        layout="centered",
    )

    st.title("⚽ Agente Explicador de Regras de Futebol")
    st.caption("RAG com LangChain e Gemini sobre o livro oficial *Regras do Jogo 2023/24*.")

    embeddings, documents, metadatas = load_index()

    with st.sidebar:
        st.header("Configurações")
        api_key = get_api_key()
        if not api_key:
            api_key = st.text_input("GEMINI_API_KEY", type="password", placeholder="Cole sua chave do Google AI Studio")

        k = st.slider("Trechos recuperados (k)", min_value=1, max_value=6, value=3)

        st.divider()
        st.subheader("Exemplos de perguntas")
        exemplos = [
            "Um jogador pode usar a mão para marcar um gol?",
            "O que caracteriza a posição de impedimento no futebol?",
            "Quando o árbitro deve aplicar cartão vermelho direto?",
            "Como funciona a cobrança de pênalti se o goleiro se adiantar?",
        ]
        for ex in exemplos:
            if st.button(ex, use_container_width=True):
                st.session_state["pending_question"] = ex

        st.divider()
        if st.button("Limpar conversa", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

        st.caption(
            f"Base indexada: **{len(documents)} trechos**\n\n"
            f"Modelo: `{LLM_MODEL}`\n\n"
            f"Embeddings: `{EMBEDDING_MODEL}`"
        )

    if not api_key:
        st.warning("Configure `GEMINI_API_KEY` nos Secrets do Streamlit Cloud, no arquivo `.env` ou na barra lateral para começar.")
        st.stop()

    qa_chain = build_qa_chain(embeddings, documents, metadatas, api_key, k)

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"Ver {len(msg['sources'])} trechos das Regras do Jogo utilizados"):
                    for i, src in enumerate(msg["sources"], start=1):
                        st.markdown(f"**Trecho {i} — Página {src['page']}**")
                        st.write(src["content"])
                        if i < len(msg["sources"]):
                            st.divider()

    prompt = st.session_state.pop("pending_question", None) or st.chat_input(
        "Faça uma pergunta sobre as regras do futebol..."
    )

    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consultando as Regras do Jogo..."):
                try:
                    resposta = qa_chain.invoke({"query": prompt})
                    texto = resposta["result"]
                    sources = [
                        {
                            "page": doc.metadata.get("page", "N/A"),
                            "content": doc.page_content,
                        }
                        for doc in resposta.get("source_documents", [])
                    ]
                    st.markdown(texto)
                    if sources:
                        with st.expander(f"Ver {len(sources)} trechos das Regras do Jogo utilizados"):
                            for i, src in enumerate(sources, start=1):
                                st.markdown(f"**Trecho {i} — Página {src['page']}**")
                                st.write(src["content"])
                                if i < len(sources):
                                    st.divider()

                    st.session_state["messages"].append(
                        {"role": "assistant", "content": texto, "sources": sources}
                    )
                except Exception as e:
                    st.error(f"Erro ao consultar o agente: {e}")


if __name__ == "__main__":
    main()
