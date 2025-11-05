import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence, RunnableParallel, RunnablePassthrough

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


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", convert_system_message_to_human=True)

parser = StrOutputParser()

joke_gen_chain = RunnableSequence(prompt1, model, parser)

parallel_chain = RunnableParallel(
    {
        "joke" : RunnablePassthrough(),
        "explanation" : RunnableSequence(prompt2, model, parser)
    }
)

final_chain = joke_gen_chain | parallel_chain

result = final_chain.invoke({"topic": "AI"})

print(result['joke'])
print(result['explanation'])
