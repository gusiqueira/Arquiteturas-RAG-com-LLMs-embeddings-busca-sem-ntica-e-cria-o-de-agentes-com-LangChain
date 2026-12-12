# Agente Explicador de Regras de Futebol com RAG (LangChain + Gemini)

[![Abrir no Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pezqnzqkf63mw5mkphnfqm.streamlit.app/)

**Demo online:** https://pezqnzqkf63mw5mkphnfqm.streamlit.app/

Projeto de **RAG (Retrieval-Augmented Generation)** sobre o livro oficial das **Regras do Jogo de Futebol (2023/24)**, usando **LangChain**, **ChromaDB / NumPy**, **Google Gemini** (`gemini-embedding-001` e `gemini-3.5-flash-lite`) e interface web em **Streamlit**.

## Estrutura do projeto

- `app.py` — Aplicação web de chat em Streamlit
- `requirements.txt` — Dependências para execução local e deploy no Streamlit Community Cloud
- `data/regras_embeddings.npz` — Índice vetorial portável pré-indexado (654 chunks) usado no app web
- `notebook/projeto-1.ipynb` — Notebook passo a passo de construção do pipeline RAG
- `notebook/chroma_regras_futebol/` — Índice vetorial ChromaDB gerado no notebook
- `fontes-de-dados/regra-do-jogo-de-/Regras_do_Jogo_2023_24.pdf` — PDF oficial das Regras do Jogo

## Executar localmente

1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
2. Crie um arquivo `.env` na raiz do projeto com sua chave da Gemini API:
   ```env
   GEMINI_API_KEY=sua_chave_aqui
   ```
3. Inicie o app:
   ```bash
   streamlit run app.py
   ```

## Deploy no Streamlit Community Cloud

1. Faça commit e push deste repositório para o GitHub (sem o arquivo `.env`, que já está no `.gitignore`).
2. Acesse [share.streamlit.io](https://share.streamlit.io) e clique em **New app**.
3. Selecione este repositório, branch `main` e arquivo principal `app.py`.
4. Em **Advanced settings → Secrets**, adicione:
   ```toml
   GEMINI_API_KEY = "sua_chave_aqui"
   ```
5. Clique em **Deploy**.
