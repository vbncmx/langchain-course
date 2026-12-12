from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


llm = ChatOpenAI(model="gpt-6-luna")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    message_content = "Search for 3 job postings for an AI engineer using langchain in the bay area on linkedin and list their details"
    result = agent.invoke({"messages": HumanMessage(content=message_content)})
    print(result)


if __name__ == "__main__": 
    main()
