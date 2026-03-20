import os
os.environ['XGB_SUPPRESS_DEFAULT_LOG_LEVEL'] = '3' # This kills the C++ warnings
import warnings
warnings.filterwarnings("ignore") # This kills the Python warnings
import joblib
import pandas as pd
from google import genai
from fastapi import FastAPI, Depends, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from fastapi import Request

from database import engine, Base
from dependencies import get_db
import models
import schemas

from auth import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token
)

from url_feature_extractor import extract_url_features


app = FastAPI()

templates = Jinja2Templates(directory="templates")

security = HTTPBearer()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create tables
Base.metadata.create_all(bind=engine)

# --- IMPROVED MODEL LOADING ---
import xgboost as xgb

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "xgboost_phishing_model.pkl")

# We use a try-except block to handle the loading without screaming
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        phishing_model = joblib.load(model_path)
except Exception as e:
    print(f"⚠️ Note: Model loaded with legacy compatibility.")
    phishing_model = joblib.load(model_path)

# ===============================
# REGISTER
# ===============================
@app.post("/register")
def register(user: schemas.UserCreate, db: Session = Depends(get_db)):

    existing_user = db.query(models.User).filter(
        (models.User.email == user.email) |
        (models.User.username == user.username)
    ).first()

    if existing_user:
        raise HTTPException(status_code=400, detail="User already exists")

    hashed_pw = hash_password(user.password)

    new_user = models.User(
        username=user.username,
        email=user.email,
        password=hashed_pw
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return {"message": "User registered successfully"}


# ===============================
# LOGIN
# ===============================
@app.post("/login")
def login(user: schemas.UserLogin, db: Session = Depends(get_db)):

    db_user = db.query(models.User).filter(
        models.User.email == user.email
    ).first()

    if not db_user:
        raise HTTPException(status_code=400, detail="Invalid credentials")

    if not verify_password(user.password, db_user.password):
        raise HTTPException(status_code=400, detail="Invalid credentials")

    token = create_access_token({"sub": db_user.email})

    login_log = models.LoginLog(user_id=db_user.id)
    db.add(login_log)
    db.commit()

    return {
        "access_token": token,
        "token_type": "bearer"
    }


# ===============================
# GET CURRENT USER
# ===============================
def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):

    token = credentials.credentials
    email = decode_access_token(token)

    if email is None:
        raise HTTPException(status_code=401, detail="Invalid token")

    user = db.query(models.User).filter(models.User.email == email).first()

    if user is None:
        raise HTTPException(status_code=401, detail="User not found")

    return user


# ===============================
# HOME PAGE
# ===============================
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ===============================
# PREDICT URL
# ===============================
@app.post("/predict")
def predict_url(
    request: schemas.URLRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    url = request.url

    # ALWAYS extract features
    features = extract_url_features(url)

    existing_prediction = db.query(models.URLPrediction).filter(
        models.URLPrediction.url == url
    ).first()

    if existing_prediction:

        result = existing_prediction.prediction
        probability = existing_prediction.probability

    else:

        df = pd.DataFrame([features])

        prediction_value = phishing_model.predict(df)[0]
        probability_value = phishing_model.predict_proba(df)[0][1]

        result = "Phishing" if prediction_value == 1 else "Legitimate"
        probability = float(probability_value)

        new_prediction = models.URLPrediction(
            url=url,
            prediction=result,
            probability=probability
        )

        db.add(new_prediction)
        db.commit()

    user_activity = models.UserActivity(
        user_id=current_user.id,
        url=url
    )

    db.add(user_activity)
    db.commit()

    if result == "Phishing":
        confidence = round(probability * 100, 2)
    else:
        confidence = round((1 - probability) * 100, 2)

    return {
        "url": url,
        "prediction": result,
        "confidence_percent": f"{confidence}%",
        "features": features
    }

# ===============================
# HISTORY
# ===============================
@app.get("/history", response_model=list[schemas.HistoryResponse])
def get_history(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    history = (
        db.query(models.UserActivity)
        .filter(models.UserActivity.user_id == current_user.id)
        .order_by(models.UserActivity.checked_at.desc())
        .all()
    )

    result = []

    for record in history:

        prediction_record = (
            db.query(models.URLPrediction)
            .filter(models.URLPrediction.url == record.url)
            .first()
        )

        if prediction_record:

            if prediction_record.prediction == "Phishing":
                confidence = round(prediction_record.probability * 100, 2)
            else:
                confidence = round((1 - prediction_record.probability) * 100, 2)

            result.append({
                "url": record.url,
                "prediction": prediction_record.prediction,
                "confidence_percent": f"{confidence}%",
                "checked_at": record.checked_at
            })

    return result


# ===============================
# CHATBOT
# ===============================
