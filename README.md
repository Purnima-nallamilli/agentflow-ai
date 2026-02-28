# 🧠 AgentFlow AI  
### Multi-Agent AI Orchestration System using LangGraph

AgentFlow AI is a structured multi-agent system built using **LangGraph** that generates, critiques, refines, and scores LinkedIn posts through iterative workflow orchestration.

This project demonstrates advanced GenAI system design concepts including:

- State-based workflow orchestration
- Multi-agent coordination
- Conditional routing
- Iterative refinement loops
- Memory checkpointing
- Structured state management

---

## 🚀 Problem Statement

Most AI applications rely on a single LLM call.  
This often produces unrefined or inconsistent outputs.

AgentFlow AI solves this by simulating collaborative intelligence using multiple agents working together in a controlled workflow.

---

## 🔄 Workflow Architecture

The system follows this structured pipeline:

Writer → Reviewer → Editor → Scorer  
If score < threshold → Loop back to Editor  
Else → End

### 🧩 Agent Responsibilities

- ✍️ **Writer Node**  
  Generates the initial LinkedIn draft.

- 🔍 **Reviewer Node**  
  Analyzes strengths, weaknesses, structure, and engagement.

- ✏️ **Editor Node**  
  Refines the post using reviewer feedback.

- ⭐ **Scorer Node**  
  Evaluates quality from 1–10.

Using **conditional edges**, the system dynamically routes execution:
- If score ≥ 8 → Workflow Ends
- If score < 8 → Loops back to Editor

This creates an **iterative AI refinement engine** instead of a one-shot generation system.

---

## 🏗️ LangGraph Concepts Implemented

### 1️⃣ StateGraph (Workflow Orchestration)

The system uses `StateGraph` to define:

- Nodes (agents)
- Edges (transitions)
- Conditional routing logic
- Entry point
- Termination condition

This enables structured execution rather than linear chaining.

---

### 2️⃣ Structured State Management (TypedDict)

A strongly defined state schema ensures controlled data flow between agents:

```python
class MyState(TypedDict):
    topic: str
    tone: str
    messages: Annotated[list, add_messages]
    drafted_post: str
    review_feedback: str
    improved_post: str
    score: int