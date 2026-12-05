# This is one of the most useful output parsers, especially when building production applications
# With PydanticOutputParser, we define a Pydantic model that describes the expected output structure.
# For example, instead of defining fields individually through ResponseSchema, we can define:

# we can use LCEL chain to combine different components of langchain like prompt->model->output parser
from langchain_groq import ChatGroq
# this import is for our pydantic model that describes our expected output structures
from pydantic import BaseModel,Field
# this import is for pydantic output parsers
from langchain_core.output_parsers import PydanticOutputParser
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

# generate format instructions for the LLM
format_instructions=parser.get_format_instructions()
print(format_instructions)

# pass these instruction in the prompt template here
chat_prompt_template=ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Follow the output formatting instructions strictly."),
    ("human", "Your question: {question}\n{format_instructions}")
])

# provide value to those placeholders using invoke on the prompt template
prompt_value=chat_prompt_template.invoke({
    "question":"Give me information about Python",
    "format_instructions":format_instructions
})

# invoke the model using the prompt template
response=chat_model_abstraction.invoke(prompt_value)
# pass the response through parser using parse , not directly passing to the constructor
# pydantic may convert valid numeric string into integer but an invalid string will not be converted
final_response=parser.parse(response.content)
print(type(final_response))
print(final_response)
#since it is a class object so we can access attributes this way
print(final_response.name)
print(final_response.year)