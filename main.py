from fastapi import FastAPI
from transformers import pipeline
from pydantic import BaseModel

app=FastAPI()

class TextInput(BaseModel):
    text:str

classifier=pipeline("sentiment-analysis")

@app.get('/')
def home():
    return {'message':"Docker  fastapi demo"}

@app.post('/predict')
def predict(data: TextInput):
    result=classifier(data.text)
    return {
        "input-Text":data.text,
        "prediction":result
    }
