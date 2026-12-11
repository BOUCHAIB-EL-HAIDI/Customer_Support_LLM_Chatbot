import requests
import streamlit as st

st.set_page_config(page_title="Customer Support LLM", page_icon="💬")
st.title("Customer Support Assistant")

API = "http://localhost:8000"

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask your question"):
    st.session_state.messages.append({
        "role": "user", "content": prompt
    })

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    API + "/chat",
                    json={"message": prompt},
                    timeout=150
                )
                response.raise_for_status()
                answer = response.json()["response"]
            except requests.RequestException as error:
                answer = f"API error: {error}"

            st.write(answer)

    st.session_state.messages.append({
        "role": "assistant", "content": answer
    })
