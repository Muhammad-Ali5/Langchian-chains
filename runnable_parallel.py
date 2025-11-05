import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence, RunnableParallel
from dotenv import load_dotenv

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found in environment variables")

prompt1 = PromptTemplate(
    template = "write a tweet about {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template = "Generate a linkedin post about {topic}",
    input_variables=["topic"]
)

model1 = ChatGoogleGenerativeAI(model="gemini-2.5-flash", convert_system_message_to_human=True)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    "tweet" : RunnableSequence(prompt1, model1, parser),
    "linkedin" : RunnableSequence(prompt2, model1, parser)
})

result = parallel_chain.invoke({"topic": "AI"})

print(result['tweet'])
print(result['linkedin'])