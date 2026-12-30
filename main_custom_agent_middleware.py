import time
from dataclasses import dataclass
from dotenv import load_dotenv
# Build custom middleware and implement logic under various stages of middleware, before_agent, before_model, after_model, after_agent
from langchain.agents import create_agent 
from langchain.messages import SystemMessage,HumanMessage, AIMessage
from langchain.chat_models import init_chat_model
from langchain.agents.middleware import AgentMiddleware,AgentState

load_dotenv()

class HooksDemo(AgentMiddleware):

    def __init__(self):
        super().__init__()
        self.start_time=0.0

    def before_agent(self, state:AgentState, runtime):
        self.start_time= time.time()
        print("before agent triggerd")

    def before_model(self, state:AgentState,runtime):
        print("before model")

    def after_model(self, state:AgentState, runtime):
        print("after model")

    def after_agent(self, state:AgentState, runtime):
        print("after agent:", time.time() - self.start_time)

agent= create_agent(model='gpt-6-luna', middleware=[HooksDemo()])

response= agent.invoke({
    'messages':[
        SystemMessage('You are a helpful assistant'),
        HumanMessage('What is PCA?')
    ]
})

print(response["messages"][-1].content)
