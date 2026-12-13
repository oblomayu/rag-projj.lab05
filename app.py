"""Интерфейс: чат с источниками, управление документами, редактор правил, журнал запросов.
Запуск: streamlit run app.py
"""
import json
import tempfile
from pathlib import Path
from urllib.parse import quote

import streamlit as st

from src import config, storage
from src.pipeline import RAGPipeline
from src.rules_engine import validate_rules

config.set_seed()
st.set_page_config(page_title="RAG: база знаний", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Загружаю модели и базу знаний…")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


pipe = get_pipeline()


def source_link(s) -> str:
    """Кликабельная ссылка на файл; для PDF открывается на нужной странице."""
    url = f"/app/static/raw/{quote(s.stored_name)}"
    if s.stored_name.lower().endswith(".pdf"):
        url += f"#page={s.page}"
    return f"[{s.filename}, стр. {s.page}]({url})"


# ----------------------------------------------------------------------------- боковая панель
with st.sidebar:
    st.header("Пользователь")
    user = st.text_input("Имя", value="user1")
    role = st.selectbox("Роль", pipe.rules.roles, help="От роли зависят доступные документы (rules.json)")
    st.divider()
    st.subheader("Параметры поиска")
    top_k = st.slider("Сколько фрагментов отдавать в LLM", 1, 10, config.TOP_K_FINAL)
    use_bm25 = st.checkbox("Гибридный поиск (BM25 + RRF)", value=config.USE_BM25)
    use_rerank = st.checkbox("Реранкер (cross-encoder)", value=config.USE_RERANKER)
    st.divider()
    st.caption(f"Эмбеддинги: {pipe.kb.embedder.signature}")
    st.caption(f"Генератор: {pipe.generator.name}" + (f" ({config.LLM_MODEL})" if pipe.generator.name == "llm" else ""))
    st.caption(f"Чанков в базе: {pipe.kb.count()}")
    if pipe.generator.name == "extractive":
        st.warning("LLM не подключена: ответы собираются из фрагментов дословно. См. README → «Подключение LLM».")

tab_chat, tab_docs, tab_rules, tab_log = st.tabs(["💬 Чат", "📂 Документы", "⚙️ Правила", "🧾 Журнал"])

# ----------------------------------------------------------------------------- чат
with tab_chat:
    if "history" not in st.session_state:
        st.session_state.history = []
    for item in st.session_state.history:
        with st.chat_message("user"):
            st.write(item["q"])
        with st.chat_message("assistant"):
            st.write(item["a"].text)
            if item["a"].sources:
                st.markdown("**Источники:**  \n" + "  \n".join(f"[{s.n}] " + source_link(s) for s in item["a"].sources))
            elif item["a"].status != "ok":
                st.caption(f"Причина: {item['a'].reason}")
            with st.expander("Детали поиска и применённые правила"):
                st.write("Правила:", item["a"].rules_applied)
                for s in item["a"].retrieved:
                    score = "" if s.score is None else f" — score {s.score:.3f}"
                    st.markdown(f"**[{s.n}]** {source_link(s)}{score}")
                    st.caption(s.snippet)

    question = st.chat_input("Задайте вопрос по базе знаний…")
    if question:
        with st.spinner("Ищу ответ…"):
            ans = pipe.ask(question, user=user, role=role, top_k=top_k, use_bm25=use_bm25, use_rerank=use_rerank)
        st.session_state.history.append({"q": question, "a": ans})
        st.rerun()

# ----------------------------------------------------------------------------- документы
with tab_docs:
    docs = storage.list_documents()
    st.subheader(f"Документы в базе: {len(docs)}")
    st.dataframe(
        [{"doc_id": d["doc_id"], "файл": d["rel_path"], "раздел": d["section"], "автор": d["author"],
          "дата": d["doc_date"], "доступ": d["access_level"], "статус": d["status"], "чанков": d["n_chunks"]}
         for d in docs], width="stretch", hide_index=True)

    st.subheader("Загрузить документ")
    with st.form("upload", clear_on_submit=True):
        up = st.file_uploader("Файл (PDF, DOCX, TXT, MD, PNG/JPG-скан)", type=[e.lstrip(".") for e in sorted(
            {".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg"})])
        c1, c2, c3 = st.columns(3)
        author = c1.text_input("Автор")
        doc_date = c2.text_input("Дата документа (ГГГГ-ММ-ДД)")
        access = c3.text_input("Уровень доступа", value="public")
        c4, c5 = st.columns(2)
        section = c4.text_input("Раздел")
        vgroup = c5.text_input("Группа версий (общий ключ у старой и новой редакции)")
        if st.form_submit_button("Загрузить и проиндексировать") and up:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / up.name
                path.write_bytes(up.getvalue())
                with st.spinner("Парсинг, чанкинг, эмбеддинги…"):
                    doc_id, n = pipe.kb.add_file(path, rel_path=up.name, author=author, doc_date=doc_date,
                                                 access_level=access or "public", section=section, version_group=vgroup)
            st.success(f"Загружено: {doc_id}, чанков: {n}")
            st.rerun()

    st.subheader("Удалить документ")
    if docs:
        target = st.selectbox("Документ", [d["doc_id"] for d in docs],
                              format_func=lambda i: next(d["rel_path"] for d in docs if d["doc_id"] == i))
        if st.button("Удалить (оригинал и чанки)", type="secondary"):
            pipe.kb.delete_document(target)
            st.rerun()

# ----------------------------------------------------------------------------- правила
with tab_rules:
    st.subheader("Редактор правил IF-THEN (rules.json)")
    st.caption("pre_retrieval — отсечение документов до поиска; post_filter — проверка ответа; fallback — что говорить, если ответа нет.")
    text = st.text_area("rules.json", value=config.RULES_PATH.read_text(encoding="utf-8"), height=420)
    if st.button("Сохранить правила"):
        try:
            parsed = json.loads(text)
            errors = validate_rules(parsed)
            if errors:
                st.error("; ".join(errors))
            else:
                config.RULES_PATH.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
                pipe.reload_rules()
                st.success("Правила сохранены и применены")
        except json.JSONDecodeError as e:
            st.error(f"Некорректный JSON: {e}")

# ----------------------------------------------------------------------------- журнал
with tab_log:
    st.subheader("История запросов")
    rows = storage.recent_queries(200)
    st.dataframe(
        [{"время": r["ts"], "кто": r["user"], "роль": r["role"], "вопрос": r["question"], "статус": r["status"],
          "ответ": r["answer"][:200],
          "источники": ", ".join(f"{s['filename']} стр.{s['page']}" for s in json.loads(r["sources"]).get("cited", []))}
         for r in rows], width="stretch", hide_index=True)
