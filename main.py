import os
from dotenv import load_dotenv
load_dotenv()
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain import hub
from langchain_community.vectorstores import Pinecone as PineconeVectorStore



embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = GoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GEMINI_API_KEY")
)
retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")


def process_pdf_and_chat(pdf_file, question):
    loader = PyPDFLoader(file_path=pdf_file.name)
    documents = loader.load()
    
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=30)
    docs = text_splitter.split_documents(documents)


    vectorstore = FAISS.from_documents(docs, embeddings)  #vector store

    
    combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
    retrieval_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)

    
    res = retrieval_chain.invoke({"input": question})
    return res["answer"]


interface = gr.Interface(
    fn=process_pdf_and_chat,
    inputs=[gr.File(label="Upload PDF", file_types=['.pdf']), 
            gr.Textbox(label="Ask a question about the PDF", placeholder="Type your question here")],
    outputs=gr.Textbox(label="Answer", lines=10),
    title="Chat with your PDF",
    description="Upload any PDF and ask questions. Get answers instantly!"
)

interface.launch()
