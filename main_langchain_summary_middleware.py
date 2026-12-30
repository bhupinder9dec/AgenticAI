#Langchain middleware summary middleware example, to summerize the conversation or email etc. 
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

load_dotenv()

agent=create_agent(
    model='gpt-6-luna',
    middleware=[
    SummarizationMiddleware(
        model='gpt-6-luna',
        max_token_before_summary =4000,
        message_to_keep= 20,
        summary_prompt='Summarize the most important key points that are relevent for the conversation.'
    )
    ]
)
