import requests
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# RAG Embedding 
load_dotenv()
embeddings=OpenAIEmbeddings(model='text-embedding-3-large')

texts=[
'I love apples.',
'I enjoy oranges.',
'I think pears taste very good.',
'I hate bananas.',
'I dislike raspberries.',
'I despise mangos',
'I love Linux.',
'I hate Windows'
]

vector_store= FAISS.from_texts(texts, embedding=embeddings)
print(vector_store.similarity_search('What fruits does the person like?',k=3))
print(vector_store.similarity_search('What fruits does the person hate?', k=3))
