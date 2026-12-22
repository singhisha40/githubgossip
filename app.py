import streamlit as st

from ingest import build_index, parse_repo_url
from rag import MODELS, answer

st.set_page_config(page_title="GitHub Repo Q&A", page_icon="💬", layout="wide")
st.title("💬 GitHub Repo Q&A")

state = st.session_state
state.setdefault("messages", [])
state.setdefault("store", None)


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for number, label, url in sources:
                safe_label = label.replace("[", "(").replace("]", ")")
                st.markdown(f"**[{number}]** [{safe_label}]({url})")


with st.sidebar:
    api_key = st.text_input("Gemini API key", type="password",
                            help="Get a free key at https://aistudio.google.com/apikey")
    repo_url = st.text_input("Public GitHub repo link",
                             placeholder="https://github.com/owner/repo")
    model_name = st.selectbox("Model", list(MODELS))
    max_chunks = st.slider("Max chunks to index", 100, 2000, 400, step=100,
                           help="Higher covers more code but uses more free quota.")

    if st.button("Load repo", type="primary", use_container_width=True):
        if not api_key or not repo_url:
            st.error("Enter your API key and a repo link.")
        else:
            bar = st.progress(0.0)
            try:
                repo = parse_repo_url(repo_url)
                store, stats = build_index(repo, api_key, max_chunks,
                                           lambda f, m: bar.progress(f, text=m))
                if state.store is not None:
                    state.store.delete_collection()
                state.update(store=store, stats=stats, repo=repo, messages=[])
            except Exception as error:
                st.error(f"Could not load repo: {error}")
            bar.empty()

    if state.store is not None:
        stats = state.stats
        st.success(f"{state.repo}: {len(stats['files'])} files, {stats['chunks']} chunks")
        if stats["truncated"]:
            st.warning("Chunk limit reached, so some files were not indexed.")
        with st.expander("Indexed files"):
            st.text("\n".join(stats["files"]))
        if st.button("Clear chat", use_container_width=True):
            state.messages = []

if state.store is None:
    st.info("Add your API key and a repo link in the sidebar, then click **Load repo**.")
    st.stop()

for message in state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

if question := st.chat_input(f"Ask about {state.repo}"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if not api_key:
            st.error("Enter your Gemini API key in the sidebar.")
            st.stop()
        try:
            with st.spinner("Thinking..."):
                text, sources = answer(question, state.messages, state.store,
                                       state.repo, api_key, MODELS[model_name])
        except Exception as error:
            st.error(f"Error: {error}")
            st.stop()
        st.markdown(text)
        show_sources(sources)
    state.messages += [{"role": "user", "content": question},
                       {"role": "assistant", "content": text, "sources": sources}]
