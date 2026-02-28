# -------------------------------
# Imports
# -------------------------------

import os
import re
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# -------------------------------
# Load Environment Variables
# -------------------------------

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in environment variables.")

# -------------------------------
# Initialize Model
# -------------------------------

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

# -------------------------------
# Prompt Templates
# -------------------------------

writer_prompt = ChatPromptTemplate.from_template("""
You are a professional LinkedIn content writer.

Write a high-engagement LinkedIn post about: {topic}

Tone: {tone}

Requirements:
- Strong opening hook
- Clear body content
- Actionable insight
- Call to action
- Relevant hashtags

Return only the LinkedIn post.
""")

writer_chain = writer_prompt | model


reviewer_prompt = ChatPromptTemplate.from_template("""
You are a LinkedIn content reviewer.

Review the following LinkedIn post:

{post}

Provide:
1. Strengths
2. Weaknesses
3. Specific improvement suggestions
4. Engagement improvement tips
""")

reviewer_chain = reviewer_prompt | model


editor_prompt = ChatPromptTemplate.from_template("""
You are a LinkedIn content editor.

Improve and rewrite the following post using the feedback provided.

Post:
{post}

Feedback:
{feedback}

Make the post:
- More engaging
- Better structured
- Professionally written

Return the fully improved post.
""")

editor_chain = editor_prompt | model


scorer_prompt = ChatPromptTemplate.from_template("""
You are a LinkedIn content quality evaluator.

Rate the following post from 1 to 10 based on:
- Engagement
- Clarity
- Structure
- Professional tone

Post:
{post}

Return only the numeric score.
""")

scorer_chain = scorer_prompt | model


# -------------------------------
# State Schema
# -------------------------------

class MyState(TypedDict):
    topic: str
    tone: str
    messages: Annotated[list, add_messages]
    drafted_post: str
    review_feedback: str
    improved_post: str
    score: int


# -------------------------------
# Agent Nodes
# -------------------------------

def writer_node(state: MyState):
    response = writer_chain.invoke({
        "topic": state["topic"],
        "tone": state["tone"],
    })

    return {
        "drafted_post": response.content,
        "messages": [response.content]
    }


def reviewer_node(state: MyState):
    response = reviewer_chain.invoke({
        "post": state["drafted_post"]
    })

    return {
        "review_feedback": response.content,
        "messages": [response.content]
    }


def editor_node(state: MyState):
    response = editor_chain.invoke({
        "post": state["drafted_post"],
        "feedback": state["review_feedback"]
    })

    return {
        "improved_post": response.content,
        "messages": [response.content]
    }


def scorer_node(state: MyState):
    response = scorer_chain.invoke({
        "post": state["improved_post"]
    })

    score_text = response.content.strip()
    match = re.search(r"\d+", score_text)
    score = int(match.group()) if match else 0

    return {
        "score": score,
        "messages": [f"Score: {score}"]
    }


# -------------------------------
# Build Graph Function
# -------------------------------

def build_agent():

    graph = StateGraph(MyState)
    memory = MemorySaver()

    graph.add_node("writer", writer_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("editor", editor_node)
    graph.add_node("scorer", scorer_node)

    graph.set_entry_point("writer")

    def conditional_check(state: MyState):
        if state["score"] >= 8:
            return END
        else:
            return "editor"

    graph.add_edge("writer", "reviewer")
    graph.add_edge("reviewer", "editor")
    graph.add_edge("editor", "scorer")

    graph.add_conditional_edges("scorer", conditional_check)

    return graph.compile(checkpointer=memory)



