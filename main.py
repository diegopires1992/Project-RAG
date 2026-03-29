# pip install python-dotenv langchain langchain-openai langchain-community langchain-chroma chromadb openai pypdf
from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

DB_PATH = "db"

prompt_template = """
Answer the user question:
{question}

based on the information below:

{knowledge_base}"""

def ask_question():
    question = input("Write your question: ")

    # load the database
    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_function)

    # compare the user question embedding against the database
    results = db.similarity_search_with_relevance_scores(question, k=4)
    if len(results) == 0 or results[0][1] < 0.7:
        print("Could not find relevant information in the knowledge base.")
        return
    
    result_texts = []
    for result in results:
        text = result[0].page_content
        result_texts.append(text)
    
    knowledge_base = "\n\n----\n\n".join(result_texts)
    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt = prompt.invoke({"question": question, "knowledge_base": knowledge_base})
    # print(prompt)

    model = ChatOpenAI()
    response_text = model.invoke(prompt).content
    print("AI response:", response_text)



ask_question()