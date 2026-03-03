from pydantic import BaseModel, EmailStr

class UserCreate(BaseModel):
    username: str
    email: EmailStr
    password: str

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class URLRequest(BaseModel):
    url: str
from datetime import datetime
from pydantic import BaseModel

class HistoryResponse(BaseModel):
    url: str
    prediction: str
    confidence_percent: str
    checked_at: datetime

    class Config:
        from_attributes = True