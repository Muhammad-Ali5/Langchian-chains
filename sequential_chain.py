import os 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found in environment variables")

prompt1 = PromptTemplate(
    template = "Generate the detailed report on \n {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template = "Generate the 5 point summary from the text \n {text}",
    input_variables=["text"]
)

model = ChatGoogleGenerativeAI()

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.result({"topic": "unemployment in Pakistan"})