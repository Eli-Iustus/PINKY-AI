# Pinky AI

A ChatGPT/Gemini-inspired Streamlit chatbot powered by Groq.

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env`:

```env
PINKY=your_groq_api_key_here
```

Run:

```bash
streamlit run app.py
```

## Features
- Multiple conversations
- New, rename, delete and search chats
- Streaming responses
- Dynamic Groq model list
- Temperature control
- Assistant modes
- Advanced system instructions
- Download current conversation
- Suggestion cards
- Responsive modern UI
