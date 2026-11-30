from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List
from typing import TypedDict
from langchain_core.prompts import ChatPromptTemplate 
from concurrent.futures import ThreadPoolExecutor
from langgraph.graph import StateGraph, START, END
load_dotenv()

llm = init_chat_model(
    model="gemini-3.6-flash",
    model_provider="google_genai",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)

class llm_schema(BaseModel):
    tasks : List[str] = Field(..., description="list of tasks performed by worker")

llm_with_schema = llm.with_structured_output(llm_schema)

class graph_schema(TypedDict):
    tasks : List[str]
    query : str
    results : List[str] 
    summary : str

# ************ Orchestrator Node ************
def orchestrator_node(state : graph_schema):

    user_query = state["query"]
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Break the user's query into a list of concrete tasks for workers to perform."),
        ("human", "{query}"),
    ])

    chain = prompt | llm_with_schema
    response = chain.invoke({"query" : user_query})
    state["tasks"] = response.tasks
    return state



# ********** Worker Node ***********
# ****** Execute funtion ******

def exceute(query : str):
    response = llm.invoke(f"here is the query {query}")
    return response

def worker_node(state : graph_schema) -> graph_schema:
    tasks = state["tasks"]
    results =[]

    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        future_results = exceute.map(exceute,tasks)
        for result in future_results:
            results.append(result)
    state["results"] = results

    return state

# ********Collector ********

def collector_node(state : graph_schema) -> graph_schema:
    results = state["results"]

    prompt = ChatPromptTemplate.from_messages([
        ("system", "you are a collector node and summarize the results"),
        ("user", {results})
    ])

    chain = prompt | llm

    response = chain.invoke({"results" : results})

    state["summary"] = response

    return state

# ***** Graph Creation *******

graph = StateGraph(graph_schema)

graph.add_node("orchestrator_node", orchestrator_node)
graph.add_node("worker_node", worker_node)
graph.add_node("collector_node", collector_node)

graph.add_edge(START, orchestrator_node)
graph.add_edge(orchestrator_node, worker_node)
graph.add_edge(worker_node, collector_node)
graph.add_edge(collector_node, END)

complex_graph = graph.compile()

final_result = complex_graph.invoke({"query":"what is the capital of india and poulation of india",
                                     "tasks": "",
                                     "results": "",
                                     "summary" : ""})





