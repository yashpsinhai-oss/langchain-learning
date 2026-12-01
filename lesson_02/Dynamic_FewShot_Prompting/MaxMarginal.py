# semantic similarity improves example relevance; it doesn't guarantee a correct LLM response.
# 4 components ->examples,embeddings,vectorestore and search,top_k
# conceptually     new user input->embeddings->vector search->top_k examples
# how does it work     examples database->similarity search->selected examples->few shot prompt->LLm
# two sentences different words but similar meaning retrieved by semantic search 

# this help in loading our keys that are present in the .env
from dotenv import load_dotenv
import os

loaded = load_dotenv()
print("Dotenv loaded:", loaded)
print("Key exists:", bool(os.getenv("GROQ_API_KEY")))
print("Working directory:", os.getcwd())

# Google Gemini for embeddings and Groq for chat model, as we have already used them in our previous rag project
# this will help us reinforce our learning by integrating with external langchain providers
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# this import is for MaxMarginalRelevance search
# suppose our input is there , then our similarity search retireves 3 examples , but all are almost identical and dont cover the other examples statuses, so instead we should retrieve examples that provide diversity
from langchain_core.example_selectors import MaxMarginalRelevanceExampleSelector  #this is the main abstraction for this
# this import is to store and search the vectors
from langchain_core.vectorstores import InMemoryVectorStore
# this import is for prompt template (few shot prompt template) and PromptTemplate
from langchain_core.prompts import FewShotPromptTemplate,PromptTemplate
# this import is for chat model
from langchain_groq import ChatGroq
# Architecture
#  user input(new sentiment review)->gemini embeddings(semantic similarity search) & Groq(final response generation)->SemanticSimilarityExampleSelector->fewshotprompt->llm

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
# initialize google gemini embedding
embeddings=GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# connecting our chat model using langchain abstraction
chat_model_abstraction=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# from_examples() handles the process of embedding and storing the examples in the vector store. 
# You don't need to manually generate embeddings or insert vectors.
# MMR balances two objectives Relevance(how similar is the examples to the input review as compared to other examples) and Diversity(how diverse is the example as compared to other examples)
example_selector=MaxMarginalRelevanceExampleSelector.from_examples(
    examples, #Our existing list of example dictionaries or examples database
    embeddings, #	Gemini embedding model
    InMemoryVectorStore, #Stores and searches example vectors
    # Langchain exposes two parameters
    fetch_k=5, # intitial number of examples to be considered
    k=2 # final number of examples to be retireved based on relevance and diversity
)

# Remember: we are learning how the selector works internally, not just connecting everything together.
# .select_examples(),It accepts a dictionary containing the input variables used for similarity search.
# example_selector selects the most relevant examples.
selected_examples=example_selector.select_examples({
    "review":"The meal was delicious and wonderful."
}
)

print(selected_examples)
# Notice that it selected the relevant examples rather than simply taking the first two entries from your list
# semantic similarity selects examples based on meaning, not sentiment labels. It doesn't guarantee that the selected examples will cover different sentiment classes.

# now integrating with few shot prompt template before that we need to get the examples selected into the example prompt to format each examples
# example_prompt formats each selected example.
example_prompt=PromptTemplate(
    input_variables=["review","sentiment"],
    template="Review: {review}\nSentiment: {sentiment}"
)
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