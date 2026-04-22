# AutoStream Social-to-Lead Agent

This project is a submission for the ServiceHive Inflx internship assignment. It implements a conversational AI agent for the fictional SaaS product **AutoStream**, a video-editing platform for content creators.

## What the agent does

- Classifies each user turn into one of three intents:
  - Casual greeting
  - Product or pricing inquiry
  - High-intent lead
- Retrieves answers from a local knowledge base stored in JSON
- Maintains conversation state across multiple turns using LangGraph memory
- Collects lead details for high-intent users
- Calls `mock_lead_capture(name, email, platform)` only after all required values are present

## Project structure

```text
.
|-- autostream_agent/
|   |-- agent.py
|   |-- intent.py
|   |-- knowledge_base.py
|   `-- lead_capture.py
|-- data/
|   `-- autostream_knowledge_base.json
|-- .env.example
|-- main.py
|-- README.md
`-- requirements.txt
```

## How to run locally

1. Create and activate a Python 3.9+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and set your Google AI API key:

```bash
GOOGLE_API_KEY=your_key_here
AUTOSTREAM_MODEL=gemini-1.5-flash
```

4. Start the interactive CLI:

```bash
python main.py
```

5. Or run the built-in sample conversation:

```bash
python main.py --demo
```

If `GOOGLE_API_KEY` is not set, the agent still runs with a deterministic fallback responder so the assignment workflow can be tested offline.

## Sample conversation

```text
You: Hi, tell me about your pricing.
Agent: Here is the AutoStream pricing from the knowledge base...

You: That sounds good, I want to try the Pro plan for my YouTube channel.
Agent: Happy to help you get started with AutoStream. Please share your name and your email address so I can capture your lead.

You: My name is Alex Carter.
Agent: Happy to help you get started with AutoStream. Please share your email address so I can capture your lead.

You: alex@example.com
Lead captured successfully: Alex Carter, alex@example.com, YouTube
Agent: Thanks! I have captured your details for the AutoStream team. Someone will reach out soon to help you get started.
```

## Architecture explanation

I chose **LangGraph** because the assignment needs reliable stateful orchestration instead of a single prompt-response loop. The conversation is modeled as a small graph with four nodes: `analyze`, `retrieve`, `capture_lead`, and `respond`. The `analyze` node classifies intent, extracts lead fields, and decides whether the turn should trigger retrieval or tool execution. The `retrieve` node performs local RAG over a JSON knowledge base containing pricing, features, and policy information. The `capture_lead` node calls the required `mock_lead_capture()` function, but only when `name`, `email`, and `platform` are all present. The `respond` node produces the final user-facing message.

State is managed with **LangGraph MemorySaver**, keyed by a session ID. This lets the agent remember prior turns, previously collected lead details, and whether lead qualification is already in progress. That memory is what allows the system to ask only for missing fields on later turns and retain context across a 5 to 6 turn conversation. Gemini 1.5 Flash is the default LLM for answer generation when a Google AI API key is available.

## WhatsApp deployment using webhooks

To deploy this on WhatsApp, I would place the LangGraph agent behind a small FastAPI or Flask service and integrate it with the **WhatsApp Business Cloud API**. Meta would send inbound user messages to a webhook endpoint in our backend. The backend would validate the webhook signature, extract the sender phone number as the session key, and pass the incoming message to the LangGraph agent. The agent response would then be sent back to WhatsApp using the outbound messages API. The same backend could also store lead captures in a CRM or database after `mock_lead_capture()` is replaced with a real service call. This design keeps WhatsApp transport separate from the core agent logic, which makes the system easier to test, monitor, and extend.
