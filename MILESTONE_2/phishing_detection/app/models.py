from sqlalchemy import Column, Integer, String, DateTime, Float, ForeignKey
from database import Base
from datetime import datetime


# 👤 USERS TABLE
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)
    password = Column(String)  # Hashed password
    created_at = Column(DateTime, default=datetime.utcnow)


# 🔐 LOGIN LOGS TABLE
class LoginLog(Base):
    __tablename__ = "login_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    login_time = Column(DateTime, default=datetime.utcnow)


# 🌐 URL PREDICTIONS TABLE (CACHING)
class URLPrediction(Base):
    __tablename__ = "url_predictions"

    id = Column(Integer, primary_key=True, index=True)
    url = Column(String, unique=True, index=True)  # unique for caching
    prediction = Column(String)
    probability = Column(Float)
    first_checked_at = Column(DateTime, default=datetime.utcnow)


# 📊 USER ACTIVITY TABLE
class UserActivity(Base):
    __tablename__ = "user_activity"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    url = Column(String)
    checked_at = Column(DateTime, default=datetime.utcnow)