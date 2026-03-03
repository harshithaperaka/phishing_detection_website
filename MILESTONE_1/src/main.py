from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import joblib
import pandas as pd
from url_feature_extractor import extract_url_features

app = FastAPI()

# Template folder
templates = Jinja2Templates(directory="templates")

# Load trained model
model = joblib.load("../models/xgboost_phishing_model.pkl")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "prediction": None
    })

@app.post("/", response_class=HTMLResponse)
async def predict(request: Request, url: str = Form(...)):
    
    features = extract_url_features(url)
    df = pd.DataFrame([features])
    result = model.predict(df)[0]

    prediction = "Phishing Website 🚨" if result == 1 else "Legitimate Website ✅"

    return templates.TemplateResponse("index.html", {
        "request": request,
        "prediction": prediction
    })