import streamlit as st
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
import tempfile

st.set_page_config(page_title="⚖️ AI Legal Assistant", layout="wide")
st.title("⚖️ AI Legal Assistant")
st.markdown("Upload contracts/case law and ask legal questions")

openai_key = st.sidebar.text_input("OpenAI API Key", type="password")

# Demo knowledge base
demo_docs = """
Employment Contract Standard Clauses:
1. Non-Compete: Employee agrees not to work for direct competitors for 2 years post-employment.
2. Confidentiality: All proprietary information must remain confidential during and after employment.
3. Severance: Employees with 5+ years service receive 1 month severance per year of service.

IP Assignment Clause:
All inventions created during employment, using company resources or related to company business, are owned by the company.

Independent Contractor Terms:
Contractor retains ownership of deliverables. Company has limited IP rights. No benefits. Payment net-30.

Case Summary - Smith v. Tech Corp (2020):
Non-compete enforceability requires: (1) legitimate business interest, (2) reasonable scope, (3) reasonable duration.
Court found 5-year non-compete too broad; 2-year upheld as reasonable.

Liability Waiver (Standard):
Company shall not be liable for indirect, consequential, or punitive damages exceeding contract value.
"""

st.sidebar.header("📚 Knowledge Base")
uploaded_file = st.sidebar.file_uploader("Upload contract/case law PDF (optional)", type=["pdf"])

if uploaded_file or True:  # Demo mode
    docs_text = demo_docs
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
            f.write(uploaded_file.read())
            try:
                loader = PyPDFLoader(f.name)
                pages = loader.load()
                docs_text = "\n".join([p.page_content for p in pages])
            except:
                st.warning("PDF parsing failed; using demo knowledge base")

    if openai_key:
        import os
        os.environ["OPENAI_API_KEY"] = openai_key
        
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_text(docs_text)
        embeddings = OpenAIEmbeddings()
        vectorstore = FAISS.from_texts(chunks, embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        llm = ChatOpenAI(model="gpt-4", temperature=0)
        qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)
        
        question = st.text_input("Ask a legal question:")
        if question:
            with st.spinner("Researching..."):
                result = qa({"query": question})
            st.markdown("### 📋 Answer")
            st.write(result["result"])
            with st.expander("📚 Source Documents"):
                for doc in result["source_documents"]:
                    st.write(doc.page_content)
    else:
        st.info("Enter OpenAI API key in sidebar to enable AI responses")

st.markdown("---")
st.caption("Demo: Uses synthesized case law. Upload real contracts/PDFs for production use.")
