from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from dotenv import load_dotenv
import os
from google import genai

app = FastAPI()

# Load .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API key not found in .env file")

client = genai.Client(api_key=api_key)

# Static & Templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("chatbot.html", {"request": request})


@app.post("/chatbot")
def chatbot(message: dict):
    try:
        user_msg = message.get("message", "")

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"""
You are PhishGuard AI, a cybersecurity assistant.

- Explain phishing clearly
- Give safe browsing tips
- Keep answers short and simple

User: {user_msg}
"""
        )

        return {"response": response.text}

    except Exception as e:
        print("Gemini Error:", e)
        return {"response": "AI assistant is currently unavailable."}