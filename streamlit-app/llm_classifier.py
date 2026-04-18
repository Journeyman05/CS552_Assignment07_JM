"""
LLM classification module.

This is step 2 of the triage pipeline. It takes the incoming ticket plus
the similar historical tickets retrieved by rag_retriever.py, builds a
structured prompt, and calls Ollama to get a recommended support team
category with confidence and reasoning.
"""

import json
import os
import re

import requests

# ---------------------------------------------------------------------------
# Config
# Note: in a production deploy these would move to an external config file.
# For now they're copied from Docker env vars set in rag-docker.yml.
# ---------------------------------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")

# These are the 8 support teams in the dataset. The LLM is constrained to
# pick exactly one of these, which keeps the output clean and parseable.
VALID_CATEGORIES = [
    "Hardware",
    "HR Support",
    "Access",
    "Miscellaneous",
    "Storage",
    "Purchase",
    "Internal Project",
    "Administrative rights",
]

# System prompt tells the model who it is and exactly what format to return.
# Explicitly banning markdown fences and thinking tags prevents output that
# breaks the JSON parser downstream.
SYSTEM_PROMPT = f"""\
You are an expert IT helpdesk triage specialist. Your job is to classify
incoming support tickets into exactly one of the following categories:

{chr(10).join(f"- {c}" for c in VALID_CATEGORIES)}

You will be given the text of a new ticket and, when available, a set of
similar historical tickets with their known categories. Your goal is to align
the new ticket with the most appropriate category based on its content
and the examples provided. Consistency with categorizing tickets is crucial.

Respond ONLY with a JSON object (no other text) containing:
- "recommended_category": one of the categories listed above
- "confidence": a float between 0.0 and 1.0
- "reasoning": a brief explanation of your classification decision

Do not wrap the JSON in markdown code fences. Do not include thinking tags.\
"""


def build_prompt(ticket_text: str, similar_tickets: list[dict] | None = None) -> list[dict]:
    """
    Build the chat messages list for Ollama.

    When similar_tickets is provided, they're included as labeled examples
    before the new ticket. This is the RAG part: the model sees what category
    similar historical tickets were assigned to and uses that as guidance.
    When similar_tickets is empty (zero-shot mode), the model goes on category
    definitions alone.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    user_parts = []
    if similar_tickets:
        user_parts.append("Here are similar historical tickets and their categories:\n")
        for i, t in enumerate(similar_tickets, 1):
            # Truncate to 300 chars to keep prompt length manageable
            user_parts.append(
                f"{i}. [Category: {t['category']}] {t['document'][:300]}"
            )
        user_parts.append("")

    user_parts.append(f"New ticket to classify:\n{ticket_text}")
    messages.append({"role": "user", "content": "\n".join(user_parts)})
    return messages


def _parse_response(content: str) -> dict:
    """
    Parse the LLM response into a dict.

    Try a direct JSON parse first, then fall back to regex extraction
    if the model added any extra text around the JSON object.
    """
    # Best case: the response is clean JSON
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Fallback: pull the first {...} block out of whatever the model returned
    match = re.search(r"\{[^{}]*\}", content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # If we still can't parse it, return a safe default so the app doesn't crash.
    # The raw content is included in reasoning so the failure is visible to the user.
    return {
        "recommended_category": "Miscellaneous",
        "confidence": 0.0,
        "reasoning": f"Failed to parse LLM response: {content[:200]}",
    }


def classify(ticket_text: str, similar_tickets: list[dict],
             on_token: callable = None) -> dict:
    """
    Classify a ticket using RAG context.

    Streams the response from Ollama so we can report progress. Each token
    chunk calls on_token(count) if provided -- handy for updating a UI counter.

    Returns dict with: recommended_category, confidence, reasoning
    """
    messages = build_prompt(ticket_text, similar_tickets)
    # Added context limit. Counter-intuitively, machines with lots of ram struggle when ollama grants huge context.
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": True,
            "options": {
                "num_ctx": 4096, 
            },
        },
        # 300s because CPU-only inference in a container can take several minutes
        timeout=300,
        stream=True,
    )
    resp.raise_for_status()

    # Accumulate token fragments into the full response
    content = ""
    token_count = 0
    for line in resp.iter_lines():
        if not line:
            continue
        chunk = json.loads(line)
        token = chunk.get("message", {}).get("content", "")
        content += token
        if token:
            token_count += 1
            if on_token:
                on_token(token_count)

    return _parse_response(content)


def classify_zero_shot(ticket_text: str) -> dict:
    """
    Classify a ticket without any RAG context.

    Used as a baseline in evaluation to measure how much the retrieval step
    actually helps. Calls the same classify() function but with an empty
    similar_tickets list, so the LLM only has the category definitions to go on.
    """
    return classify(ticket_text, similar_tickets=[])

# Adding purely for the app's UI to show the model
def get_model_info() -> str:
    """
    Return the name of the LLM model being used.
    """
    return OLLAMA_MODEL
