# why do we need output parser -> most of the time LLMs repond as plain text but sometimes our applications require structured output for it to be parsed and consumed in python

# What is StrOutputParser->When you invoke an LLM, its response might not be a plain Python string. For example, ChatGroq typically returns an AIMessage object.
# The response contains more than just the text. It is an object with attributes such as:
# - content
# - response_metadata
# - usage_metadata
# But sometimes we only need the textual content,That's where StrOutputParser comes in,It converts the LLM output into a plain Python string.
# without parser AIMessage(content="Langchain is....")  , with parser "Langchain is...."

# we can use LCEL chain to combine different components of langchain like prompt->model->output parser
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser

chat_model_abstraction=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

response_withoutParser=chat_model_abstraction.invoke("What is langchain?")
print(type(response_withoutParser))
print(response_withoutParser.content)

# initializes parser, does not process the LLM response
strOutput_parser=StrOutputParser()
# pass the response through parser using invoke , not directly passing to the constructor
response_withParser=strOutput_parser.invoke(response_withoutParser)
print(type(response_withParser))
print(response_withParser)