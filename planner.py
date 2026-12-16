"""Step 2: a planner splits the question, then the Step 1 agent parts do the work."""
import re
import sys

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from agent import MAX_TOKENS, State, answer, llm, reflect, search

MAX_TOTAL_SEARCHES = 4  # up to 3 planned searches + 1 follow-up


class PlanState(State):
    plan: list[str]  # the sub-questions


class Plan(BaseModel):
    sub_questions: list[str] = Field(description="2 or 3 short web search questions")


def plan(state: PlanState):
    out = llm.with_structured_output(Plan, include_raw=True, method="json_schema").with_retry(stop_after_attempt=3).invoke(
        "Split this question into 2 or 3 short, different web search questions "
        f"that together answer it: {state['question']}"
    )
    used = (out["raw"].usage_metadata or {}).get("total_tokens", 0)
    parsed = out["parsed"]
    subs = parsed.sub_questions[:3] if parsed else []
    return {"plan": subs or [state["question"]], "tokens": state["tokens"] + used}


def research(state: PlanState):
    """Search once for every sub-question, collecting all sources."""
    current = dict(state)
    for sub in state["plan"]:
        current.update(search({**current, "query": sub}))
    return {"sources": current["sources"], "queries": current["queries"]}


def route(state: PlanState):
    if (
        not state["query"]
        or state["query"] in state["queries"]
        or len(state["queries"]) >= MAX_TOTAL_SEARCHES
        or state["tokens"] >= MAX_TOKENS
    ):
        return "answer"
    return "search"


graph = StateGraph(PlanState)
graph.add_node("plan", plan)
graph.add_node("research", research)
graph.add_node("reflect", reflect)
graph.add_node("search", search)
graph.add_node("answer", answer)
graph.add_edge(START, "plan")
graph.add_edge("plan", "research")
graph.add_edge("research", "reflect")
graph.add_conditional_edges("reflect", route, ["search", "answer"])
graph.add_edge("search", "reflect")
graph.add_edge("answer", END)
app = graph.compile()


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    result = app.invoke(
        {"question": question, "query": "", "queries": [], "sources": [],
         "tokens": 0, "answer": "", "plan": []},
        {"recursion_limit": 15},
    )
    print("\n" + result["answer"] + "\n\nSources:")
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", result["answer"])}
    for i, s in enumerate(result["sources"], 1):
        if i in cited:
            print(f"[{i}] {s['title']} - {s['url']}")
    print(f"\nPlan: {result['plan']}")
    print(f"Searches: {result['queries']}\nTokens: {result['tokens']}")
