from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import ollama

import streamlit as st
import os
from dotenv import load_dotenv

os.environ["OPENAI_API_KEY"]=os.getenv("MY_OPENAI_API_KEY")
os.environ["LANGCHAIN_API_KEY"]=os.getenv("MY_LANGCHAIN_API_KEY")
os.environ["GROQ_API_KEY"]=os.getenv("MY_GROQ_API_KEY")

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

## ollama open sourse llm
# llm=ollama(model="Gemma 3")
llm=ChatGroq(groq_api_key=os.environ["GROQ_API_KEY"],model_name="gemma2-9b-it",temperature=0.1,max_tokens=1024)
output_parser=StrOutputParser()
chain = prompt|llm|output_parser

if input_text:
    st.write(chain.invoke({"question": input_text}))

