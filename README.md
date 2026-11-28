# Health Assistant Chatbot

A starter LLM chatbot built with **LangGraph**, **LangChain**, **Hugging Face + PyTorch**, and the live **NIH MedlinePlus Health Topics API**.

## Architecture

```
User Symptoms
     │
     ▼
[triage_node] ──(emergency red flags)──► [emergency_node] ──► Urgent 911 Guidance
     │
 (non-emergency)
     ▼
[retrieve_node] ──► NIH MedlinePlus Web Service (live official health topics)
     │
     ▼
[diagnose_node] ──► Hugging Face / PyTorch LLM (LangChain) ──► Possible Conditions + Next Steps + Citations
```

## Setup

Create an isolated virtual environment inside this project folder and install dependencies:

```powershell
cd "c:\Users\renati.divya\OneDrive - Subex Limited\Divya\Data Science\AI Projects\HealthAssistantChatbot"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

(Optional) Copy `.env.example` to `.env` to change the Hugging Face model:
- Default (CPU-friendly): `Qwen/Qwen2.5-0.5B-Instruct`
- GPU-recommended alternatives: `Qwen/Qwen2.5-3B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct` (requires `HF_TOKEN`)

## Run

Interactive chat:
```powershell
$env:PYTHONPATH="src"
python -m health_assistant.cli
```

Single query:
```powershell
$env:PYTHONPATH="src"
python -m health_assistant.cli --query "I have a sore throat, mild fever, and body aches for two days"
```

Run unit tests (fast, no model download needed):
```powershell
$env:PYTHONPATH="src"
pytest
```
