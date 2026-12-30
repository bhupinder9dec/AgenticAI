import requests
from dotenv import load_dotenv

from langchain.agents import create_agent

# from langchain_anthropic import ChatAnthropic
# from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model

from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, trim_messages
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

#1. Load the PDF file

loader= PyPDFLoader('D:/Project/Multi_AI_Models/Constitution_of_India_Article_15_16.pdf')
docs= loader.load()

#2. Split into small chunks(keeps input token low and search accurate)
splitter= RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks= splitter.split_documents(docs)

#3. Embed chunks using OpenAI's cheapest embedding model ($0.02 / 1M tokens)
embeddings = OpenAIEmbeddings(model='text-embedding-3-small')
vector_store= InMemoryVectorStore.from_documents(chunks,embeddings)

# Retrive only top 3 most relavent chunks per question
retriever= vector_store.as_retriever(kwargs=3)

#4. Initialize gpt-6-luna with detrministic settings
llm=ChatOpenAI(
    model='gpt-6-luna',
    temperature=1,
    reasoning_effort='none',
    max_tokens=200,
)

#5. Build the RAG chain 
prompt = ChatPromptTemplate.from_template("""
Answer the question using ONLY the context below.
If the answer is not in the context. say "I don't know based on the document."

Context:
{context}

Question: {question}
"""
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

#6. Ask a question
question= "what benifit a scheduled castes people should take?"

answer= rag_chain.invoke(question)
print("Answer:", answer)

# Embed the pdf/text file to the RAG llm with inMemory vector store.
