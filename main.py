from __future__ import annotations

import argparse


def run_demo(agent: AutoStreamAgent, session_id: str) -> None:
    demo_messages = [
        "Hi, tell me about your pricing.",
        "That sounds good, I want to try the Pro plan for my YouTube channel.",
        "My name is Alex Carter.",
        "alex@example.com",
    ]

    for message in demo_messages:
        print(f"You: {message}")
        response = agent.chat(message, session_id=session_id)
        print(f"Agent: {response}\n")


def run_interactive(agent: AutoStreamAgent, session_id: str) -> None:
    print("AutoStream assistant is ready. Type 'exit' to stop.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Session closed.")
            break
        if not user_input:
            continue

        response = agent.chat(user_input, session_id=session_id)
        print(f"Agent: {response}\n")


def main() -> None:
    try:
        from dotenv import load_dotenv
        from autostream_agent import AutoStreamAgent
    except ModuleNotFoundError as exc:
        missing_dependency = exc.name or "a required package"
        raise SystemExit(
            f"Missing dependency: {missing_dependency}. "
            "Install the project requirements first with `pip install -r requirements.txt`."
        ) from exc

    load_dotenv()

    parser = argparse.ArgumentParser(description="Run the AutoStream social-to-lead agent.")
    parser.add_argument(
        "--session-id",
        default="local-cli-session",
        help="Session identifier used by LangGraph memory.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the sample assignment conversation instead of interactive mode.",
    )
    args = parser.parse_args()

    agent = AutoStreamAgent()
    if args.demo:
        run_demo(agent, args.session_id)
    else:
        run_interactive(agent, args.session_id)


if __name__ == "__main__":
    main()
