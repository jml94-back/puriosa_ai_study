#tool calling : 외부 기능을 가져와서 사용하기

from langchain_openai import ChatOpenAI
import os

from dotenv import load_dotenv
load_dotenv()

api_key = os.environ["MONOROUTER_API_KEY"].strip()
base_url = "https://monogpt.kr/api/monorouter/v1/"

llm = ChatOpenAI(
    model_name="gpt-5-nano",
    # model_name="gpt-5.6-terra",
    temperature=0,
    max_tokens=3000,
    api_key=api_key,
    base_url=base_url,
)

# pip install langchain_tavily
from langchain_tavily import TavilySearch

web_search = TavilySearch(
    max_result = 3,
)
# result = web_search.invoke({"query":"삼성전자의 오늘 주가"})
# print(result["results"][-1]["content"])

# pip install -U ddgs
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_community.tools import DuckDuckGoSearchRun
web_search2 = DuckDuckGoSearchRun( max_result = 5)
# result = web_search.invoke({"query":"삼성전자의 오늘 주가"})
# print(result)
# # print(result["results"][-1]["content"])
# exit()

tools=[web_search, web_search2]

llm_with_tools = llm.bind_tools(tools)

from typing import Annotated,TypedDict
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode,tools_condition

#메모리추가
from langgraph.checkpoint.memory import InMemorySaver


######## 1. State 정의
class State(TypedDict):
    messages : Annotated[list,add_messages]
    search_result: str
    analysis_result: str

######## 2. node 정의
def search_agent(state : State):
    print("검색 에이전트 실행")
    question = state["messages"][-1].content

    result = web_search.invoke(
        {
            "query":question
        }
    )
    return {"search_result":str(result)}

def analysis_agent(state : State):
    print("분석 에이전트 실행")
    question = state["messages"][-1].content

    result = llm.invoke(
        f"다음 질문을 기존 지식을 바탕으로 분석해줘.\n{question}"
    )
    return {"analysis_result":str(result)}

def merge_agent(state : State):
    # result = (
    #     state["search_result"]+"\n\n"+
    #     "========================="+"\n"+
    #     state["analysis_result"]
    # )
    # return {
    #     "messages":[("assistant",result)]
    # }

    print("결과 통합 에이전트 에이전트 실행")

    prompt = f"""
    다음 두 결과를 종합하여 최종 답변을 작성해줘.
    
    [원 질문]
    {state["messages"][-1].content}

    [웹 검색 결과]
    {state["search_result"]}

    [AI 분석 결과]
    {state["analysis_result"]}

    검색 결과를 우선적으로 참고하고,
    최신 정보와 기존 분석을 구분해서 설명해줘.
    """

    print(state["messages"][-1].content)

    response = llm.invoke(prompt)

    return {
        "messages":[response]
    }

######## 3. 그래프 구성
graph_builder = StateGraph(State)
graph_builder.add_node(search_agent)
graph_builder.add_node(analysis_agent)
graph_builder.add_node(merge_agent)

######## 4. 엣지 추가
graph_builder.add_edge(START, "search_agent")
graph_builder.add_edge(START, "analysis_agent")

graph_builder.add_edge("search_agent", "merge_agent")
graph_builder.add_edge("analysis_agent", "merge_agent")
graph_builder.add_edge("merge_agent", END)
# graph_builder.add_edge("chatbot", END) 필요 없음.
######## 5. 그래프 컴파일
graph = graph_builder.compile()

######## 6. 그래프 실행
response = graph.invoke(
    {
        "messages":[("user","노래 '학교 가는 길'")]
    }
)

for i, msg in enumerate(response["messages"]):
    print(f"[{i}] {msg.type} : {msg.content}")



import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO

png_data=graph.get_graph().draw_mermaid_png()

img = Image.open(BytesIO(png_data))

plt.figure(figsize=(12,8))
plt.imshow(img)
# plt.axes("off")
plt.show()

