import logging
import os
import re

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DB_PATH = os.getenv("DB_PATH", "db")
TOP_K = int(os.getenv("TOP_K", "4"))
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.7"))
NORMALIZE_OUTPUT = os.getenv("NORMALIZE_OUTPUT", "true").lower() == "true"

prompt_template = """
Answer the user question:
{question}

based on the information below:

{knowledge_base}
"""

def ask_question():
    question = input("Write your question: ")
    if not question.strip():
        print("Question cannot be empty.")
        logger.warning("User submitted an empty question.")
        return

    try:
        logger.info("Initializing embeddings and vector DB at path '%s'.", DB_PATH)
        embedding_function = OpenAIEmbeddings()
        db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_function)
    except Exception:
        print("Failed to initialize embedding model or vector database.")
        logger.exception("Initialization failure for embeddings/vector DB.")
        return

    try:
        results = db.similarity_search_with_relevance_scores(question, k=TOP_K)
    except Exception:
        print("Failed to retrieve data from the vector database.")
        logger.exception("Similarity search failed.")
        return

    if len(results) == 0:
        logger.info("No retrieval results for question '%s'.", question)
        print("Could not find relevant information in the knowledge base.")
        return

    top_score = results[0][1]
    logger.info("Top relevance score: %.4f (threshold %.4f).", top_score, RELEVANCE_THRESHOLD)
    if top_score < RELEVANCE_THRESHOLD:
        print("Could not find relevant information in the knowledge base.")
        return

    result_texts = []
    for result in results:
        text = result[0].page_content
        result_texts.append(text)

    knowledge_base = "\n\n----\n\n".join(result_texts)

    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt_value = prompt.invoke({
        "question": question,
        "knowledge_base": knowledge_base
    })

    try:
        model = ChatOpenAI()
        response_text = model.invoke(prompt_value).content
    except Exception:
        print("Failed to generate response from the language model.")
        logger.exception("Model invocation failed.")
        return

    if NORMALIZE_OUTPUT:
        # Collapse broken line-wrapping often seen in PDF-driven generations.
        response_text = response_text.replace("\u2028", " ").replace("\u2029", " ").replace("\xa0", " ")
        response_text = " ".join(response_text.split())
        response_text = re.sub(r"\s+", " ", response_text).strip()

    print("AI response:", response_text)

if __name__ == "__main__":
    ask_question()
