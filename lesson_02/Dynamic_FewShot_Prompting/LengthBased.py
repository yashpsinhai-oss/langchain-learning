# Imagine your example database contains 100 examples, and some reviews are very long.
# Even if we select only relevant examples, the resulting prompt might become too large.
# This can increase token usage and potentially exceed the model's context or token budget.
# LengthBasedExampleSelector addresses this by selecting examples based on their length, helping keep the overall prompt within a desired size.

# Unlike the previous two selectors, this one doesn't use embeddings or vector similarity, that is why we have removed all the embeddings import,initialization also
# How does this work  -> calculates length of each formatted examples->considers the length of new input->adds examples in their existing order while they fit wihtin max_length->stops when the next examples exceeds the available length

# this help in loading our keys that are present in the .env
from dotenv import load_dotenv
import os

loaded = load_dotenv()
print("Dotenv loaded:", loaded)
print("Key exists:", bool(os.getenv("GROQ_API_KEY")))
print("Working directory:", os.getcwd())


# this import is for LengthBasedExampleSelector search
from langchain_core.example_selectors import LengthBasedExampleSelector  #this is the main abstraction for this
# this import is for prompt template (few shot prompt template) and PromptTemplate
from langchain_core.prompts import FewShotPromptTemplate,PromptTemplate
# this import is for chat model
from langchain_groq import ChatGroq

# examples database or list of dictionary
examples = [
    {
        "review": "The food was terrible.",
        "sentiment": "Negative"
    },
    {
        "review": "I absolutely loved the experience.",
        "sentiment": "Positive"
    },
    {
        "review": "The service was okay.",
        "sentiment": "Neutral"
    },
    {
        "review": "The customer support was extremely disappointing.",
        "sentiment": "Negative"
    },
    {
        "review": "The meal was delicious and wonderful.",
        "sentiment": "Positive"
    },
    {
        "review": "The experience was average.",
        "sentiment": "Neutral"
    }
]

# connecting our chat model using langchain abstraction
chat_model_abstraction=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# now integrating with few shot prompt template before that we need to get the examples selected into the example prompt to format each examples
# example_prompt formats each selected example.
example_prompt=PromptTemplate(
    input_variables=["review","sentiment"],
    template="Review: {review}\nSentiment: {sentiment}"
)

# accepts examples,example_prompt,max_length,get_text_length,examples_length as keyword arguments not positional unlike the other two
example_selector=LengthBasedExampleSelector(
    #instead of putting all examples into the LLM we only put the ones that are within desired size
    examples=examples, #Our existing list of example dictionaries or examples database
    example_prompt=example_prompt,
    max_length=35,
)

# Remember: we are learning how the selector works internally, not just connecting everything together.
# .select_examples(),It accepts a dictionary containing the input variables used for checking which examples are put into the prompt
# example_selector selects the most relevant examples based on length
selected_examples=example_selector.select_examples({
    "review":"The meal was delicious and wonderful."
}
)

print(selected_examples)
# Notice that it selected the relevant examples based on length 

# FewShotPromptTemplate combines the formatted examples with the prefix and suffix.
few_shot_prompt_template = FewShotPromptTemplate(
    examples=examples, #instead of putting all examples into the LLM we only put the k relevant queries
    example_prompt=example_prompt,
    prefix="Classify the sentiment.",
    suffix="Review: {input}\nSentiment:",
    input_variables=["input"]
)

# The final prompt goes to Groq through our LCEL chain. using pipe operator
# construct the final prompt by replacing the input with dynamic value using invoke
chain=few_shot_prompt_template | chat_model_abstraction

response=chain.invoke({
    "input":"The food was fantastic!"
})

print(response.content)