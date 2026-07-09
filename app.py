import streamlit as st
from bs4 import BeautifulSoup

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.schema import Document

st.set_page_config(page_title="Samsung Support Chatbot")
st.title("🤖 Samsung Support Chatbot")

# Sidebar
st.sidebar.title("Configuration")
api_key = st.sidebar.text_input(
    "OpenAI API Key",
    type="password"
)

if api_key == "":
    st.info("Enter your OpenAI API key.")
    st.stop()


# Load HTML
@st.cache_resource
def load_vectorstore():

    with open("Samsung.html", "r", encoding="utf-8") as f:
        html = f.read()

    soup = BeautifulSoup(html, "html.parser")

    # Remove unwanted tags
    for tag in soup(["script", "style", "noscript"]):
        tag.extract()

    text = soup.get_text(separator="\n")

    text = "\n".join(
        line.strip()
        for line in text.splitlines()
        if line.strip()
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    docs = [Document(page_content=c) for c in chunks]

    embeddings = OpenAIEmbeddings(
        api_key=api_key
    )

    vectorstore = FAISS.from_documents(
        docs,
        embeddings
    )

    return vectorstore


vectorstore = load_vectorstore()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=api_key,
    temperature=0
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(
        search_kwargs={"k":4}
    ),
    return_source_documents=True
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Ask about Samsung washing machine...")

if query:

    st.session_state.messages.append(
        {"role":"user","content":query}
    )

    with st.chat_message("user"):
        st.markdown(query)

    result = qa(query)

    answer = result["result"]

    with st.chat_message("assistant"):
        st.markdown(answer)

        with st.expander("Source"):
            for doc in result["source_documents"]:
                st.write(doc.page_content[:600])

    st.session_state.messages.append(
        {
            "role":"assistant",
            "content":answer
        }
    )
