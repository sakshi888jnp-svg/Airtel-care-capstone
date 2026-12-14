"""E4: the care console. Run locally:  streamlit run app.py   (offline: no key, no network, no URL)."""
import json

import streamlit as st

import rag
from guards import guard
from mock_llm import FALLBACK, REFUSAL

st.title("Care desk assistant")


@st.cache_resource
def get_store():
    choice = json.load(open("outputs/rag_choice.json"))
    return choice, rag.build_store(choice["strategy"])


choice, store = get_store()
if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: %s" % decision)
        outcome = "blocked (%s)" % decision
    else:
        reply = rag.answer(question, store, choice["k"], choice["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
        else:
            st.success(reply)
        outcome = reply
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("**History**")
for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s  \n**A:** %s" % (item["question"], item["outcome"]))
    st.sidebar.divider()
