# This is an important LCEL component because it allows you to integrate your own Python logic into a LangChain pipeline.
# RunnableLambda converts your Python function into a runnable, so you can connect it using |.

# What is RunnableLambda?
# So far, you've connected LangChain components:
# Prompt → Chat Model → Output Parser
# But what if you want to execute a custom Python function between these components?
# For example:
# - Calculate the length of a product review.
# - Convert text to uppercase.
# - Extract specific information from a dictionary.
# - Apply custom business logic before sending data to an LLM.
# You can use RunnableLambda to wrap a normal Python function and make it usable in an LCEL chain.

# we can use LCEL chain to combine different components of langchain like prompt->model->output parser
from langchain_groq import ChatGroq
# this import is for strOutputparser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate

chat_model_abstraction=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# initializing stroutputparser
parser1=StrOutputParser()

def count_characters(data: dict):
    review = data["product_review"]

    return {
        "product_review": review,
        "character_count": len(review)
    }

count_chain=RunnableLambda(count_characters)

# invoking the count chain independently
lambda_response = count_chain.invoke({
    "product_review": """I purchased these wireless headphones last week.
The sound quality is excellent and the battery lasts
for a long time. However, the build quality feels cheap
for the price."""
})

print(lambda_response)

# Create prompt which contains the count also
chat_prompt_template_summary = ChatPromptTemplate.from_messages([
    ("system", "Provide a brief analysis of this review. Also mention the character count in your response."),
    ("human", "The product review: {product_review} & \n Character Count: {character_count}")
])

# Create chain combining the coun chain and the LCEL default chain pipeline components
chain1=count_chain |chat_prompt_template_summary| chat_model_abstraction | parser1

# The final output is a dictionary.

# invoke the combined chain with product review
response=chain1.invoke({
    # now we have connected 2 diff chains
    "product_review":"""I purchased these wireless headphones last week.
The sound quality is excellent and the battery lasts
for a long time. However, the build quality feels cheap
for the price."""
})

print(type(response))
print(response)