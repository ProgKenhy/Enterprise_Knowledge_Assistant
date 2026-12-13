import asyncio

from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from eka.agent.nodes import RAGNodes, refuse
from eka.agent.state import AgentInput, AgentState
from eka.agent.tools import ToolContext
from eka.core.indexing.vector_store import isolated_qdrant
from eka.core.rag.pipeline import RAGQueryPipeline

MAX_ATTEMPTS = 1


def route(state: AgentState) -> str:
    if state.get("timed_out"):
        return "refuse"
    if state["sufficient"]:
        return "generate"
    return "rewrite" if state["attempts"] < MAX_ATTEMPTS else "refuse"


def build_graph(pipeline: RAGQueryPipeline):
    """Use invoke in synchronous scripts and await ainvoke in the API event loop."""
    nodes = RAGNodes(pipeline)

    async def isolated_search(state: AgentState) -> dict:
        async with isolated_qdrant():
            return await nodes.retrieve(state)

    graph = StateGraph(AgentState, input_schema=AgentInput, context_schema=ToolContext)
    graph.add_node(
        "retrieve",
        RunnableLambda(lambda state: asyncio.run(isolated_search(state)), afunc=nodes.retrieve),
    )
    for node in (nodes.router, nodes.grade, nodes.rewrite, nodes.generate):
        graph.add_node(
            node.__name__,
            RunnableLambda(lambda state, fn=node: asyncio.run(fn(state)), afunc=node),
        )
    graph.add_node("refuse", refuse)
    graph.add_node("answer", nodes.answer)
    graph.add_node("list_documents", nodes.list_documents)
    graph.add_node("delete_document", nodes.delete_document)
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        lambda state: state["action"],
        {
            "search_kb": "retrieve",
            "list_documents": "list_documents",
            "delete_document": "delete_document",
            "answer": "answer",
            "refuse": "refuse",
        },
    )
    for name in ("answer", "list_documents", "delete_document"):
        graph.add_edge(name, END)
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", route, ["generate", "rewrite", "refuse"])
    for source, target in (("rewrite", "retrieve"), ("generate", END)):
        graph.add_conditional_edges(
            source, lambda state: bool(state.get("timed_out")), {True: "refuse", False: target}
        )
    graph.add_edge("refuse", END)
    return graph.compile()
