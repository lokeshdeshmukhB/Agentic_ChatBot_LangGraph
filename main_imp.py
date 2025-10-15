from dotenv import load_dotenv
import os

from typing import Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from typing import Literal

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

# this is structured output formate
class MessageClassifier(BaseModel):
    message_type:Literal["emotional","logical"]=Field(          
        ...,
        description="Classify the message into one of the following categories: emotional, logical"
    )



class State(TypedDict):
    messages:Annotated[list,add_messages]
    message_type:str| None
    # is just defining the type of information

def classify_message(state:State):
    last_message=state["messages"][-1]
    classifier_llm=llm.with_structured_output(MessageClassifier)
    result= classifier_llm.invoke([
        {
            "role":"system",
            "content":"""Classify the user's message into one of the following categories: 'emotional': if it asked emotional support ,therapy,deals with feelings,or personal issues. 'logical': if it asked for factual information,advice,or practical solutions."""
        },
        {
            "role":"user",
            "content":last_message.content
        }
    ])
    return {"message_type":result.message_type}



   
    

def therapist_agent(state:State):
    last_message=state["messages"][-1]
    messages=[
        {
            "role":"system",
            "content":"""You are a compassionate therapist. Provide empathetic and supportive responses to the user's emotional needs. If the user asks for advice, offer guidance on how to handle their emotions. If the user asks for information, provide relevant resources or solutions. """
        },
        {
            "role":"user",
            "content":last_message.content
        }
    ]
    reply=llm.invoke(messages)
    return {"messages":[{"role":"assistant","content":reply.content}]}

def logical_agent(state:State):
    last_message=state["messages"][-1]
    messages=[
        {
            "role":"system",
            "content":"""You are a knowledgeable assistant. Provide clear and concise responses to the user's logical inquiries. If the user asks for advice, offer practical solutions. If the user asks for information, provide accurate and relevant details."""
        },
        {
            "role":"user",
            "content":last_message.content
        }
    ]
    reply=llm.invoke(messages)
    return {"messages":[{"role":"assistant","content":reply.content}]}

graph_builder=StateGraph(State)

graph_builder.add_node("classifier",classify_message)
graph_builder.add_node("therapist",therapist_agent)
graph_builder.add_node("logical",logical_agent)

graph_builder.add_edge(START,"classifier")

graph_builder.add_conditional_edges(
    "classifier",
    lambda state: state.get("message_type", "logical"),
    {
        "emotional":"therapist",
        "logical":"logical"
    }
)
graph_builder.add_edge("therapist",END)
graph_builder.add_edge("logical",END)


graph=graph_builder.compile()
def run_chatbot():
    state={"messages":[],"message_type":None}
    while True:
        user_input=input("Message: ")
        if user_input.lower() in ["exit","quit"]:
            print("Exiting the chatbot. Goodbye!")
            break
        state["messages"]=state.get("messages",[])+[{"role":"user","content":user_input}]
        state=graph.invoke(state)
        if state.get("messages") and len(state["messages"])>0:
            last_message=state["messages"][-1]
            print(f"Assistant: {last_message.content}")

if __name__=="__main__":
    run_chatbot()
