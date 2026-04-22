from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal, Optional, TypedDict, Union

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:  # pragma: no cover - optional dependency during static review
    ChatGoogleGenerativeAI = None

from .intent import classify_intent, extract_lead_details, should_retrieve_from_kb
from .knowledge_base import LocalKnowledgeBase
from .lead_capture import REQUIRED_LEAD_FIELDS, is_lead_complete, mock_lead_capture


class AutoStreamState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    intent: str
    lead_info: dict[str, str]
    missing_fields: list[str]
    should_retrieve: bool
    should_capture_lead: bool
    retrieved_context: str
    lead_captured: bool
    lead_capture_result: str


class AutoStreamAgent:
    def __init__(
        self,
        knowledge_base_path: Optional[Union[str, Path]] = None,
    ) -> None:
        kb_path = Path(knowledge_base_path or "data/autostream_knowledge_base.json")
        self.knowledge_base = LocalKnowledgeBase(kb_path)
        self.llm = self._build_llm()
        self.memory = MemorySaver()
        self.graph = self._build_graph()

    def chat(self, user_message: str, session_id: str = "default-session") -> str:
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=user_message)]},
            config={"configurable": {"thread_id": session_id}},
        )
        return self._last_ai_message(result["messages"]).content

    def _build_graph(self):
        workflow = StateGraph(AutoStreamState)
        workflow.add_node("analyze", self._analyze_turn)
        workflow.add_node("retrieve", self._retrieve_context)
        workflow.add_node("capture_lead", self._capture_lead)
        workflow.add_node("respond", self._respond)

        workflow.add_edge(START, "analyze")
        workflow.add_conditional_edges(
            "analyze",
            self._route_after_analyze,
            {
                "retrieve": "retrieve",
                "capture_lead": "capture_lead",
                "respond": "respond",
            },
        )
        workflow.add_conditional_edges(
            "retrieve",
            self._route_after_retrieve,
            {
                "capture_lead": "capture_lead",
                "respond": "respond",
            },
        )
        workflow.add_edge("capture_lead", "respond")
        workflow.add_edge("respond", END)

        return workflow.compile(checkpointer=self.memory)

    def _analyze_turn(self, state: AutoStreamState) -> AutoStreamState:
        user_message = self._last_user_message(state).content
        lead_info = dict(state.get("lead_info", {}))

        previous_missing_fields = [
            field for field in state.get("missing_fields", []) if not lead_info.get(field)
        ]
        lead_capture_in_progress = bool(previous_missing_fields) or (
            state.get("intent") == "high_intent_lead" and not state.get("lead_captured", False)
        )

        expected_fields = {
            field for field in REQUIRED_LEAD_FIELDS if not lead_info.get(field)
        }
        extracted_fields = extract_lead_details(
            user_message,
            expected_fields=expected_fields,
            allow_bare_name=lead_capture_in_progress and "name" in expected_fields,
        )
        lead_info.update(extracted_fields)

        intent = classify_intent(user_message, lead_capture_in_progress=lead_capture_in_progress)
        missing_fields = [field for field in REQUIRED_LEAD_FIELDS if not lead_info.get(field)]
        should_capture_lead = (
            intent == "high_intent_lead"
            and is_lead_complete(lead_info)
            and not state.get("lead_captured", False)
        )
        should_retrieve = should_retrieve_from_kb(
            user_message,
            lead_capture_in_progress=lead_capture_in_progress,
        )

        return {
            "intent": intent,
            "lead_info": lead_info,
            "missing_fields": missing_fields,
            "should_retrieve": should_retrieve,
            "should_capture_lead": should_capture_lead,
            "lead_captured": state.get("lead_captured", False),
            "lead_capture_result": state.get("lead_capture_result", ""),
            "retrieved_context": "",
        }

    def _retrieve_context(self, state: AutoStreamState) -> AutoStreamState:
        query = self._last_user_message(state).content
        documents = self.knowledge_base.retrieve(query)
        return {"retrieved_context": self.knowledge_base.format_context(documents)}

    def _capture_lead(self, state: AutoStreamState) -> AutoStreamState:
        lead_info = state["lead_info"]
        capture_result = mock_lead_capture(
            lead_info["name"],
            lead_info["email"],
            lead_info["platform"],
        )
        return {
            "lead_captured": True,
            "lead_capture_result": capture_result,
            "missing_fields": [],
        }

    def _respond(self, state: AutoStreamState) -> AutoStreamState:
        user_message = self._last_user_message(state).content
        intent = state.get("intent", "product_or_pricing_inquiry")
        missing_fields = state.get("missing_fields", [])

        if state.get("should_capture_lead"):
            response = (
                "Thanks! I have captured your details for the AutoStream team. "
                "Someone will reach out soon to help you get started."
            )
        elif intent == "high_intent_lead" and missing_fields:
            response = self._build_missing_fields_prompt(missing_fields)
        elif state.get("retrieved_context"):
            response = self._answer_with_context(
                user_message=user_message,
                context=state["retrieved_context"],
                intent=intent,
            )
        else:
            response = (
                "Hi! I can help with AutoStream pricing, features, and sign-up support. "
                "Ask me about plans, policies, or tell me if you'd like to get started."
            )

        return {"messages": [AIMessage(content=response)]}

    def _route_after_analyze(
        self, state: AutoStreamState
    ) -> Literal["retrieve", "capture_lead", "respond"]:
        if state.get("should_retrieve"):
            return "retrieve"
        if state.get("should_capture_lead"):
            return "capture_lead"
        return "respond"

    def _route_after_retrieve(
        self, state: AutoStreamState
    ) -> Literal["capture_lead", "respond"]:
        if state.get("should_capture_lead"):
            return "capture_lead"
        return "respond"

    def _answer_with_context(self, *, user_message: str, context: str, intent: str) -> str:
        if self.llm is None:
            return self._fallback_answer(user_message=user_message, context=context, intent=intent)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are AutoStream's sales assistant. Answer only from the supplied context. "
                    "Be concise, accurate, and helpful. If a detail is not in the context, say so.",
                ),
                (
                    "human",
                    "Intent: {intent}\n"
                    "User message: {user_message}\n"
                    "Knowledge base context:\n{context}\n\n"
                    "Write a natural answer for the user.",
                ),
            ]
        )
        chain = prompt | self.llm
        try:
            response = chain.invoke(
                {
                    "intent": intent,
                    "user_message": user_message,
                    "context": context,
                }
            )
            response_text = getattr(response, "text", response.content)
            if isinstance(response_text, str):
                return response_text.strip()
            return str(response_text).strip()
        except Exception:
            # If the provider rejects a legacy alias or the request fails,
            # preserve the assignment workflow with the local KB-backed answer.
            return self._fallback_answer(
                user_message=user_message,
                context=context,
                intent=intent,
            )

    def _fallback_answer(self, *, user_message: str, context: str, intent: str) -> str:
        lowered = user_message.lower()

        if any(keyword in lowered for keyword in ("price", "pricing", "cost", "plan", "plans")):
            return (
                "Here is the AutoStream pricing from the knowledge base:\n"
                "- Basic Plan: $29/month, 10 videos/month, 720p resolution.\n"
                "- Pro Plan: $79/month, unlimited videos, 4K resolution, and AI captions."
            )

        if "refund" in lowered:
            return "AutoStream does not offer refunds after the first 7 days from purchase."

        if "support" in lowered:
            return "24/7 support is available only on the Pro Plan."

        if any(keyword in lowered for keyword in ("feature", "features", "caption", "captions", "4k", "720p")):
            return (
                "AutoStream offers two plans. Basic includes 10 videos per month with 720p exports. "
                "Pro includes unlimited videos, 4K exports, and AI captions."
            )

        if intent == "casual_greeting":
            return (
                "Hi! I can help with AutoStream pricing, features, refund policy, support, "
                "or getting you signed up."
            )

        return f"Based on the AutoStream knowledge base, here's what I found:\n{context}"

    @staticmethod
    def _build_missing_fields_prompt(missing_fields: list[str]) -> str:
        field_labels = {
            "name": "your name",
            "email": "your email address",
            "platform": "your creator platform (YouTube, Instagram, etc.)",
        }
        requested_fields = [field_labels[field] for field in missing_fields]

        if len(requested_fields) == 1:
            field_phrase = requested_fields[0]
        elif len(requested_fields) == 2:
            field_phrase = f"{requested_fields[0]} and {requested_fields[1]}"
        else:
            field_phrase = ", ".join(requested_fields[:-1]) + f", and {requested_fields[-1]}"

        return (
            "Happy to help you get started with AutoStream. "
            f"Please share {field_phrase} so I can capture your lead."
        )

    @staticmethod
    def _build_llm():
        if ChatGoogleGenerativeAI is None:
            return None

        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            return None

        model_name = AutoStreamAgent._resolve_model_name(
            os.getenv("AUTOSTREAM_MODEL", "gemini-1.5-flash")
        )
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0,
        )

    @staticmethod
    def _resolve_model_name(model_name: str) -> str:
        normalized = model_name.strip()
        if normalized.startswith("models/"):
            normalized = normalized.split("/", 1)[1]

        legacy_aliases = {
            "gemini-1.5-flash-latest": "gemini-1.5-flash",
            "gemini-1.5-pro-latest": "gemini-1.5-pro",
        }
        return legacy_aliases.get(normalized, normalized)

    @staticmethod
    def _last_user_message(state: AutoStreamState) -> HumanMessage:
        for message in reversed(state["messages"]):
            if isinstance(message, HumanMessage):
                return message
        raise ValueError("No user message found in state.")

    @staticmethod
    def _last_ai_message(messages: list[BaseMessage]) -> AIMessage:
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                return message
        raise ValueError("No AI response found in state.")
