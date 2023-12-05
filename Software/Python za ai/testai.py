from langchain.chat_models import ChatOpenAI
from langchain.llms import OpenAI
from langchain.schema import HumanMessage
from langchain.prompts import PromptTemplate
from langchain.prompts.chat import ChatPromptTemplate
import json

with open ("prompts.json", "r") as f:
    templates = json.load(f)

with open ("key","r") as f:
    OPENAI_API_KEY = f.read()


TEMPERATURE = 0

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=TEMPERATURE, openai_api_key=OPENAI_API_KEY)

