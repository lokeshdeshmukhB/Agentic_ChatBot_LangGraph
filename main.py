from dotenv import load_dotenv
import os

from typing import Annotated
from langgraph.graph import StateGraph, START, END# type: ignore
from langgraph.graph.message import add_messages # type: ignore
from langchain.chat_models import init_chat_model
from typing_extensions import TypedDict

# Load API key
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize Groq LLM
llm = init_chat_model(
    model="llama-3.3-70b-versatile",  # replace with your Groq model if different
    model_provider="groq",            # explicitly tell LangChain this is a Groq model
    api_key=GROQ_API_KEY,
    temperature=0.7
)

class State(TypedDict):
    messages:Annotated[list,add_messages]# is just defining the type of information 

graph_builder=StateGraph(State)

def chatbot(state:State):
    return {"messages":[llm.invoke(state["messages"])]}
graph_builder.add_node("chatbot",chatbot)
graph_builder.add_edge(START,"chatbot")
graph_builder.add_edge("chatbot",END)
graph=graph_builder.compile()
user_input=input("Enter your message: ")
state=graph.invoke({"messages":[{"role":"user","content":user_input}]})
print(state["messages"][-1].content)
