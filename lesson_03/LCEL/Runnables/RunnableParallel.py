# Imagine you want an LLM to analyse a product review in two different ways:
# - Generate a short summary.
# - Identify the sentiment.
# With a normal sequential pipeline, you might execute one operation and then the other.
# With RunnableParallel, both operations receive the same input and execute concurrently. Their outputs are combined into a dictionary.

# we can use LCEL chain to combine different components of langchain like prompt->model->output parser
from langchain_groq import ChatGroq
# this import is for strOutputparser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from langchain_core.prompts import ChatPromptTemplate

chat_model_abstraction=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# initializing stroutputparser
parser1=StrOutputParser()

# Create two separate prompt for getting the sentiment and review from the LLm
chat_prompt_template_summary = ChatPromptTemplate.from_messages([
    ("system", "You role is to summarize the product review provided by user"),
    ("human", "summarize the product review: {product_review}")
])

chat_prompt_template_sentiment = ChatPromptTemplate.from_messages([
    ("system", "You role is to analyze the sentiment of product review provided by user"),
    ("human", "analyze the sentiment of product review: {product_review}")
])

# Create two separate chain for getting the sentiment and review from the LLm
chain1=chat_prompt_template_summary | chat_model_abstraction | parser1
chain2=chat_prompt_template_sentiment | chat_model_abstraction | parser1

# Each value must be a runnable (or a supported runnable-like callable).
# Every branch receives the same input.
runnable_chain=RunnableParallel({
    "summary": chain1,
    "sentiment": chain2
})
# Each result is stored against its corresponding dictionary key.
# The final output is a dictionary.

# invoke the parelle chains with the same input that is the product review
response=runnable_chain.invoke({
    # now we have connected 3 diff langcihain components using chain , whereas we were earlier calling invoke thrice independently and manually passing our response to parser
    "product_review":"""I purchased these wireless headphones last week.
The sound quality is excellent and the battery lasts
for a long time. However, the build quality feels cheap
for the price."""
})

print(type(response))
print(response)