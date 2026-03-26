from fastapi import FastAPI
from rag import build_index, query_rag
from fastapi.middleware.cors import CORSMiddleware
import requests
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = FastAPI()

# Enable CORS (for frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 🔥 Simple in-memory conversation memory
memory = []

# 🔥 Build FAISS index on startup
@app.on_event("startup")
def startup_event():
    build_index()


@app.get("/chat")
def chat(q: str):
    global memory

    # Step 1: Get relevant context from RAG
    context = query_rag(q)

    # Step 2: Add user message to memory
    memory.append({"role": "user", "content": q})

    # Step 3: Prepare messages for LLM
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant.\n"
                "Answer naturally and clearly.\n"
                "Use the provided context strictly.\n"
                "Do NOT mention documents or sections.\n\n"
                f"Context:\n{context}"
            )
        }
    ] + memory[-6:]  # keep last 6 messages for context

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.1-8b-instant",
                "messages": messages,
                "temperature": 0.3
            }
        )

        data = response.json()

        # Debug log (optional)
        print("Groq response:", data)

        if "choices" in data:
            answer = data["choices"][0]["message"]["content"]

            # Step 4: Save assistant reply to memory
            memory.append({"role": "assistant", "content": answer})

            return {"response": answer}
        else:
            return {"response": "⚠️ Model failed, fallback used", "context": context}

    except Exception as e:
        print("❌ Error:", e)
        return {"response": "⚠️ Server error", "context": context}
