from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

BASE_FOLDER = "base"

def create_db():
    documents = load_documents()
    chunks = split_chunks(documents)
    vectorize_chunks(chunks)

def load_documents():
    loader = PyPDFDirectoryLoader(BASE_FOLDER, glob="*.pdf")
    documents = loader.load()
    return documents

def split_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(documents)
    print(len(chunks))
    return chunks

def vectorize_chunks(chunks):
    db = Chroma.from_documents(chunks, OpenAIEmbeddings(), persist_directory="db")
    print("Vector database created")

create_db()