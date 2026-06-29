from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["OPENAI_API_KEY"]=os.getenv("MY_OPENAI_API_KEY")
os.environ["LANGCHAIN_API_KEY"]=os.getenv("MY_LANGCHAIN_API_KEY")
os.environ["LANGSMITH_TRACING"]="true"
os.environ["LANGSMITH_ENDPOINT"]="https://api.smith.langchain.com"
os.environ["LANGSMITH_API_KEY"]=os.getenv("MY_LANGCHAIN_API_KEY")
os.environ["LANGSMITH_PROJECT"]="Langchain chatbot"


prompt=ChatPromptTemplate.from_messages(
    [
        ("system","You are anhelpful AI assistant. Provide insightfu; response to user queries"),
        ("user","Question: {question}")
    ]
)

## Streamlit code
st.title("My First Langchain Framework Based App")
st.title("Langchain Open AI Chatbot App")

input_text=st.text_input("Write your query here")

## open AI LLM
llm=ChatOpenAI(model="gpt-3.5-turbo")
output_parser=StrOutputParser()
chain = prompt|llm|output_parser

if input_text:
    st.write(chain.invoke({"question": input_text}))

