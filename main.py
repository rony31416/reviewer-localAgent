from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriver

llm = OllamaLLM(model="llama3.2")

template = """
You are an expert in answering questions about a pizza restaurant.

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in answering questions about a pizza restaurant."),
    ("human", template)
])

chain = prompt | llm

while True:
    print("\n\n--------------------------------------")
    question = input("Ask your question (q for quit): ")
    print("\n\n")

    if question == 'q' :
        break
    reviews = retriver.invoke(question)
    result = chain.invoke({
    "reviews": reviews,
    "question": question })
    print(result)
