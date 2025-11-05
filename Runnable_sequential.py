import os 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence
from dotenv import load_dotenv

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found in environment variables")

prompt1 = PromptTemplate(
    template = "write a joke about {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template = "explain the following joke {text}",
    input_variables=["text"]
)

model1 = ChatGoogleGenerativeAI(model="gemini-1.5-flash", convert_system_message_to_human=True)

parser = StrOutputParser()

chain = RunnableSequence(prompt1, model1, parser, prompt2, model1, parser)

result = chain.invoke({"topic": "AI"})

print(result)