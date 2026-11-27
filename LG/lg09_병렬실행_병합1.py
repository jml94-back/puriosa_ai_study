from typing import Annotated,TypedDict
from langgraph.graph import StateGraph,START,END

######## 1. State 정의
class State(TypedDict):
    question : str
    search_result: str
    analysis_result: str
    final_result: str

######## 2. node 정의
# 검색 노드
def search_agent(state : State):
    print("검색 에이전트 실행")
    return {
        "search_result":"엔비디아는 AI GPU 시장의 주요 기업이다."
    }

#분석 노드
def analysis_agent(state : State):
    print("분석 에이전트 실행")
    return {
            "analysis_result":"AI 반도체 수요 증가가 성장 요인이다."
        }

# 결과 통합 노드
def merge_agent(state : State):
    result = (
        state["search_result"]+"\n"+
        state["analysis_result"]
    )
    return{
        "final_result":result
    }

######## 3. 그래프 구성
builder = StateGraph(State)
builder.add_node("search_agent",search_agent)
builder.add_node("analysis_agent",analysis_agent)
builder.add_node("merge_agent",merge_agent)

#병렬 실행
builder.add_edge(START, "search_agent")
builder.add_edge(START, "analysis_agent")
builder.add_edge("search_agent","merge_agent")
builder.add_edge("analysis_agent","merge_agent")
builder.add_edge("merge_agent",END)

# builder.compile()

# memory = InMemorySaver()

graph = builder.compile()

######## 6. 그래프 실행
# query = "내가 누구게"

#메모리 저장
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO

png_data=graph.get_graph().draw_mermaid_png()

img = Image.open(BytesIO(png_data))

plt.figure(figsize=(12,8))
plt.imshow(img)
plt.axes("off")
plt.show()