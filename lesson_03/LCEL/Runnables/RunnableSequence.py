# In LCEL, RunnableSequence represents a sequence of Runnable components executed one after another.
# we can use LCEL chain to combine different components of langchain like prompt->model->output parser using pipe operator
# The pipe (|) operator creates a RunnableSequence behind the scenes.

# we can use LCEL chain to combine different components of langchain like prompt->model->output parser
from langchain_groq import ChatGroq
# this import is for strOutputparser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from langchain_core.prompts import ChatPromptTemplate

chat_model_abstraction=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# initializing stroutputparser
parser1=StrOutputParser()

# Create a separate prompt for experiment 3 without format_instructions as we are passing format_instructions for all prompt but for 3rd exp it is not needed
chat_prompt_template_str = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful tutor."),
    ("human", "Explain the following topic: {topic}")
])
# now for exp3 add strOutputparser initialized to the chain , now no need to pass our response manually directly to the parser instead since its part of the pipleine it will be executed or passed automatically by langchain itself
# final_response=parser.parse(response.content)
chain_exp3=chat_prompt_template_str | chat_model_abstraction | parser1
# Both create a sequential pipeline. The | syntax is simply a more concise way to compose runnables.
runnable_chain=RunnableSequence(
    chat_prompt_template_str,
    chat_model_abstraction,
    parser1
)

response1=chain_exp3.invoke({
    # now we have connected 3 diff langcihain components using chain , whereas we were earlier calling invoke thrice independently and manually passing our response to parser
    "topic":"Python Decorator"
})

response2=runnable_chain.invoke({
    # now we have connected 3 diff langcihain components using RunnableSequence , whereas we were earlier calling invoke on the chain created using the pipe operator
    "topic":"Python Decorator"
})

print(type(response1))
print(response1)

print(type(response2))
print(response2)