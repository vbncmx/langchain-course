from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """Schema for a source used by an agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for an agent response"""

    answer: str = Field(description="The agent's answer to the query")
    sources: list[Source] = Field(
        default_factory=list, description="List of sources, used to generate the answer"
    )


llm = ChatOpenAI(model="gpt-6-luna")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    message_content = "Search for 3 job postings for an AI engineer using langchain in the bay area on linkedin and list their details"
    result = agent.invoke({"messages": HumanMessage(content=message_content)})
    print(result)


if __name__ == "__main__":
    main()
