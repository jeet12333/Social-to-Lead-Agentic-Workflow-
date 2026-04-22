from __future__ import annotations


REQUIRED_LEAD_FIELDS = ("name", "email", "platform")


def mock_lead_capture(name: str, email: str, platform: str) -> str:
    message = f"Lead captured successfully: {name}, {email}, {platform}"
    print(message)
    return message


def is_lead_complete(lead_info: dict[str, str]) -> bool:
    return all(lead_info.get(field) for field in REQUIRED_LEAD_FIELDS)

