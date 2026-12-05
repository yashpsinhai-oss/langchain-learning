# Until now, we've manually executed individual components:
# Now we'll connect them using the pipe operator:
# chain = prompt | llm | parser
# The chain automatically passes the output of one component as the input of the next.


# This is one of the most useful output parsers, especially when building production applications
# With PydanticOutputParser, we define a Pydantic model that describes the expected output structure.
# For example, instead of defining fields individually through ResponseSchema, we can define:

# we can use LCEL chain to combine different components of langchain like prompt->model->output parser
from langchain_groq import ChatGroq
# this import is for our pydantic model that describes our expected output structures
from pydantic import BaseModel,Field
# this import is for pydantic output parsers
from langchain_core.output_parsers import PydanticOutputParser
# this import is for strOutputparser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

chat_model_abstraction=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# With PydanticOutputParser, we define a Pydantic model that describes the expected output structure.
class ProgrammingLanguage(BaseModel):
    #BaseModel lets us define a reusable Python data model with type annotations, validation rules and field descriptions. ResponseSchema primarily defines the expected output fields and their descriptions.
    name: str = Field(description="Name of the programming language")
    type: str = Field(description="Category of the language")
    creator: str = Field(description="Creator of the language")
    year: int = Field(description="Year of release")

# initializes parser, does not process the LLM response,here we provide the example for our structured response format using pydantic model which has name description and type
# ProgrammingLanguage -> Model Class
# ProgrammingLanguage() -> Model Instance
parser=PydanticOutputParser(pydantic_object=ProgrammingLanguage)#Parser configured with that model.
# initializing stroutputparser
parser1=StrOutputParser()
# generate format instructions for the LLM
format_instructions=parser.get_format_instructions()
print(format_instructions)

# pass these instruction in the prompt template here
chat_prompt_template=ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Follow the output formatting instructions strictly."),
    ("human", "Your question: {question}\n{format_instructions}")
])

# provide value to those placeholders using invoke on the prompt template
# prompt_value=chat_prompt_template.invoke({
#     "question":"Give me information about Python",
#     "format_instructions":format_instructions
# })

# exp1 chain of chatpromptemplate and chat model abstraction
chain_exp1=chat_prompt_template | chat_model_abstraction
response=chain_exp1.invoke({
    # now we have connected 2 diff langcihain components using chain , whereas we were earlier calling invoke twice independently
    "question":"Give me information about Python",
    "format_instructions":format_instructions
})

final_response=parser.parse(response.content)

print(type(final_response))
print(final_response)

# invoke the model using the prompt template
# response=prompt_value.invoke()
# pass the response through parser using parse , not directly passing to the constructor
# pydantic may convert valid numeric string into integer but an invalid string will not be converted

# now for exp2 add parser initialized to the chain , now no need to pass our response manually directly to the parser instead since its part of the pipleine it will be executed or passed automatically by langchain itself
# final_response=parser.parse(response.content)
chain_exp2=chat_prompt_template | chat_model_abstraction | parser
response=chain_exp2.invoke({
    # now we have connected 3 diff langcihain components using chain , whereas we were earlier calling invoke twice independently and manually passing our response to parser
    "question":"Give me information about Python",
    "format_instructions":format_instructions
})

print(type(response))
print(response)

# Create a separate prompt for experiment 3 without format_instructions as we are passing format_instructions for all prompt but for 3rd exp it is not needed
chat_prompt_template_str = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "Explain the following topic: {question}")
])
# now for exp3 add strOutputparser initialized to the chain , now no need to pass our response manually directly to the parser instead since its part of the pipleine it will be executed or passed automatically by langchain itself
# final_response=parser.parse(response.content)
chain_exp3=chat_prompt_template_str | chat_model_abstraction | parser1
response1=chain_exp3.invoke({
    # now we have connected 3 diff langcihain components using chain , whereas we were earlier calling invoke thrice independently and manually passing our response to parser
    "question":"Give me information about Python"
})

print(type(response1))
print(response1)