from __future__ import annotations

import re
from typing import Optional


GREETING_KEYWORDS = {
    "hello",
    "hi",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
}

INQUIRY_KEYWORDS = {
    "price",
    "pricing",
    "cost",
    "plan",
    "plans",
    "feature",
    "features",
    "refund",
    "refunds",
    "support",
    "resolution",
    "videos",
    "captions",
    "4k",
    "720p",
    "policy",
}

HIGH_INTENT_KEYWORDS = {
    "sign up",
    "signup",
    "subscribe",
    "buy",
    "purchase",
    "start",
    "get started",
    "try",
    "trial",
    "interested",
    "ready",
    "book demo",
    "contact sales",
    "want the pro plan",
    "want pro plan",
    "want to try",
}

PLATFORM_ALIASES = {
    "youtube": "YouTube",
    "instagram": "Instagram",
    "tiktok": "TikTok",
    "linkedin": "LinkedIn",
    "facebook": "Facebook",
    "twitter": "Twitter/X",
    "x": "Twitter/X",
    "twitch": "Twitch",
    "snapchat": "Snapchat",
    "pinterest": "Pinterest",
}

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
EXPLICIT_NAME_PATTERNS = [
    re.compile(r"\bmy name is\s+([A-Za-z][A-Za-z .'-]{1,40})\b", re.IGNORECASE),
    re.compile(r"\bthis is\s+([A-Za-z][A-Za-z .'-]{1,40})\b", re.IGNORECASE),
    re.compile(r"\bcall me\s+([A-Za-z][A-Za-z .'-]{1,40})\b", re.IGNORECASE),
]
DIRECT_NAME_PATTERN = re.compile(r"^(?:i am|i'm)\s+([A-Za-z][A-Za-z .'-]{1,40})[.!]?$", re.IGNORECASE)
BARE_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z .'-]{1,40}$")
COMMON_NON_NAMES = {
    "interested",
    "ready",
    "looking",
    "want to try",
    "want pro plan",
    "subscribe",
    "signup",
}


def classify_intent(message: str, lead_capture_in_progress: bool = False) -> str:
    lowered = normalize_text(message)

    if lead_capture_in_progress:
        return "high_intent_lead"

    if any(keyword in lowered for keyword in HIGH_INTENT_KEYWORDS):
        return "high_intent_lead"

    if any(keyword in lowered for keyword in INQUIRY_KEYWORDS) or "?" in message:
        return "product_or_pricing_inquiry"

    if any(keyword in lowered for keyword in GREETING_KEYWORDS):
        return "casual_greeting"

    return "product_or_pricing_inquiry"


def should_retrieve_from_kb(message: str, lead_capture_in_progress: bool = False) -> bool:
    if lead_capture_in_progress:
        return False

    lowered = normalize_text(message)
    if "?" in message:
        return True

    return any(keyword in lowered for keyword in INQUIRY_KEYWORDS)


def extract_lead_details(
    message: str,
    *,
    expected_fields: Optional[set[str]] = None,
    allow_bare_name: bool = False,
) -> dict[str, str]:
    expected_fields = expected_fields or {"name", "email", "platform"}
    details: dict[str, str] = {}

    if "email" in expected_fields:
        email_match = EMAIL_PATTERN.search(message)
        if email_match:
            details["email"] = email_match.group(0)

    if "platform" in expected_fields:
        lowered = normalize_text(message)
        for alias, canonical_name in PLATFORM_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", lowered):
                details["platform"] = canonical_name
                break

    if "name" in expected_fields:
        extracted_name = _extract_name(message, allow_bare_name=allow_bare_name)
        if extracted_name:
            details["name"] = extracted_name

    return details


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _extract_name(message: str, *, allow_bare_name: bool) -> Optional[str]:
    for pattern in EXPLICIT_NAME_PATTERNS:
        match = pattern.search(message)
        if match:
            return _clean_name(match.group(1))

    direct_match = DIRECT_NAME_PATTERN.match(message.strip())
    if direct_match:
        candidate = _clean_name(direct_match.group(1))
        if candidate.lower() not in COMMON_NON_NAMES:
            return candidate

    if allow_bare_name and BARE_NAME_PATTERN.match(message.strip()):
        candidate = _clean_name(message.strip())
        if "@" not in candidate and candidate.lower() not in COMMON_NON_NAMES:
            return candidate

    return None


def _clean_name(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip(" .,!")
    return cleaned.title()
