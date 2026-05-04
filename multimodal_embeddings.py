from typing import List
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from langchain.embeddings.base import Embeddings

class CLIPEmbeddings(Embeddings):
    def __init__(self, model_name="openai/clip-vit-base-patch32", device="cpu"):
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def _normalize(self, x):
        return F.normalize(x, p=2, dim=-1)

    # ---- TEXT ----
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            feats = self.model.get_text_features(**inputs)
        feats = self._normalize(feats).cpu().numpy()
        return feats.tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    # ---- IMAGE ----
    def embed_image(self, image: Image.Image) -> List[float]:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feats = self.model.get_image_features(**inputs)
        feats = self._normalize(feats).cpu().numpy()
        return feats[0].tolist()