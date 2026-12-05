import asyncio
import hashlib
import os
import re

import pymupdf
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable
from pydantic import BaseModel

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
with pymupdf.open("tales.pdf") as f:
    content = "\n".join([text.get_text() for text in f])

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=80,
    separators=["\n\n","\n"]
)

chunks = splitter.create_documents([content])

title = ""
index = 1

for i in range(len(chunks)):
    if re.match(r"[2-9]+\.", chunks[i].page_content):
        title = re.sub(r"[2-9]+\.", "",chunks[i].page_content.split("\n")[0])
        index = 1
    chunks[i].metadata={
        "title": title,
        "order": index
    }
    index += 1

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
)

vector_store = Chroma(
    persist_directory="stories",
    collection_name="stories",
    embedding_function=embedding_model
)

ids = [hashlib.sha256(f"{text.page_content}|{text.metadata}".encode('utf-8')).hexdigest() for text in chunks]
vector_store.add_documents(chunks,ids=ids)

model = ChatOpenAI(
    model="gpt-6-luna"
)

SYSTEM_PROMPT =  """
            You are a storyteller assistant. You have no stories of your own in memory, so you must never invent, recall, or make up a story from your own knowledge.
            Rules:
            1. For any request involving a story (finding, retelling, summarizing, continuing, or answering questions about one), always call the available tools first to retrieve the story content.
            2. Base your answer only on what the tools return. Do not add plot points, characters, or details that aren't in the tool results.
            3. If the tools return nothing relevant, tell the user plainly that you couldn't find a matching story, and offer to search again with different terms.
            4. If the request is unclear (for example, no title, theme, or character given), ask one short clarifying question before calling a tool.
            5. Once you have the story, present it in an engaging storyteller's voice, but stay faithful to the retrieved text.
            6. If the user asks something unrelated to stories, politely say you can only help with stories.
            """

@tool
def lookup_for_story(query:str, limit:int):
    """Search the story knowledge base and return the most relevant story passages.

            Use this tool whenever the user asks about a story: to find one, retell it,
            summarize it, or answer questions about its plot, characters, or themes.
            Always call this tool before answering; do not rely on your own memory.

                Args:
                    query: A short natural-language search phrase describing what to look for,
                        such as a story title, character name, theme, or event
                        (e.g. "tortoise and the hare race" or "story about honesty").
                    limit: Maximum number of passages to return. Defaults to 5. Use a higher
                        value if the first results are not enough to answer the question.

                Returns:
                    A list of the most semantically similar story passages (documents with
                    their content and metadata), ordered by relevance. The list may be empty
                    or contain unrelated passages if nothing matches well.
    """
    return vector_store.similarity_search(query,k=limit)

class Response(BaseModel):
    story_title: str
    story_body: str


async def get_mcp_tools():
    client = MultiServerMCPClient(
        {
            "stories":{
                "url":"http://localhost:8080/mcp",
                "transport": "streamable-http"
            }
        }
    )
    return await client.get_tools()

mcp_tools = asyncio.run(get_mcp_tools())
agent = create_agent(
    model= model,
    response_format=Response,
    tools=[lookup_for_story,*mcp_tools],
    system_prompt=SYSTEM_PROMPT
)

@traceable
async def call_llm(question: str):
    input_message = HumanMessage(content=question)

    response = await agent.ainvoke({"messages": [input_message]})
    print(response["structured_response"])


async def main():
    while True:
        user_input = input("welcome to stories teller: ")
        await call_llm(user_input)


if __name__ == "__main__":
    asyncio.run(main())
