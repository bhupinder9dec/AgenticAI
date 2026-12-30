import requests
from dotenv import load_dotenv
# pip install faiss-cpu
# pip install langchain_community
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

embeddings=OpenAIEmbeddings(model='text-embedding-3-large')

texts=[
'Apples makes very good computers.',
'I believe Apple is innovative!'
'I love apples.',
'I am a fan of MacBooks.',
'I enjoy oranges.',
'I like Lenevo Thinkpads.',
'I think pears taste very good.'
]

vector_store= FAISS.from_texts(texts, embedding=embeddings)
print(vector_store.similarity_search('Apple are my favorite food.',k=7))
print(vector_store.similarity_search('Linux is a great operating system.', k=7))
