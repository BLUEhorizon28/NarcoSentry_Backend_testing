import torch
from transformers import BertTokenizer, BertForSequenceClassification

class DrugDetector:
    def __init__(self, model_name="bert-base-uncased"):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2   # 0 = Safe, 1 = Drug Sale
        )
        self.model.eval()

    def predict(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            prediction = torch.argmax(logits, dim=-1).item()
        return "🚨 Illicit Drug Sale Detected" if prediction == 1 else "✅ Safe"
