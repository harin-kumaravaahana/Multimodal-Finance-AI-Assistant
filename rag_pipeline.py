import json
import platform
from io import BytesIO
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image
from pdf2image import convert_from_bytes
from pypdf import PdfReader

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.memory import ConversationBufferMemory
from multimodal_embeddings import CLIPEmbeddings

class MultiModalStore:
    def __init__(self, persist_dir="./chroma_db"):

        # TEXT STORE
        self.text_embed = HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={"device": "cpu"}
        )

        self.text_store = Chroma(
            persist_directory=f"{persist_dir}/text",
            embedding_function=self.text_embed
        )

        # IMAGE STORE
        self.clip = CLIPEmbeddings()

        self.image_store = Chroma(
            persist_directory=f"{persist_dir}/image",
            embedding_function=self.clip
        )

# Set Tesseract path (Windows)
if platform.system() == "Windows":
    pytesseract.pytesseract.tesseract_cmd = r"D:\Tesseract-OCR\tesseract.exe"


class MultimodalRAGPipeline:

    def __init__(self, chroma_db_path: str = "./chroma_db"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={'device': 'cpu'}
        )

        self.store = MultiModalStore(persist_dir=chroma_db_path)

        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.1,
            max_tokens=2000
        )

        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

    # ---------------- OCR HELPERS ----------------

    def preprocess(self, image):
        img = np.array(image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]
        return thresh

    def extract_text_from_image(self, image: Image) -> str:
        try:
            processed = self.preprocess(image)
            text = pytesseract.image_to_string(processed, config="--psm 6")
            return text if text.strip() else "No text extracted"
        except Exception as e:
            return f"OCR Error: {str(e)}"

    def extract_text_from_pdf(self, pdf_bytes: bytes) -> str:
        try:
            # Try direct text extraction first
            reader = PdfReader(BytesIO(pdf_bytes))
            text = ""

            for page in reader.pages:
                text += page.extract_text() or ""

            if len(text.strip()) > 50:
                return text

            # Fallback to OCR
            images = convert_from_bytes(pdf_bytes)
            extracted = []

            for img in images:
                processed = self.preprocess(img)
                extracted.append(
                    pytesseract.image_to_string(processed, config="--psm 6")
                )

            return "\n".join(extracted)

        except Exception as e:
            return f"PDF Extraction Error: {str(e)}"

    # ---------------- FIELD EXTRACTION ----------------

    def extract_financial_fields(self, text: str) -> Dict:
        prompt = f"""
        Extract financial fields as JSON:
        vendor_name, line_items, subtotal, tax, total_amount, billing_date, description

        TEXT:
        {text[:3000]}

        Return ONLY JSON. Use "N/A" if missing.
        """

        try:
            response = self.llm.invoke([
                SystemMessage(content="Return only JSON"),
                HumanMessage(content=prompt)
            ])

            content = response.content.strip()

            if content.startswith("```"):
                content = content.replace("```json", "").replace("```", "")

            return json.loads(content)

        except Exception:
            return {
                "vendor_name": "Unknown",
                "line_items": [],
                "subtotal": "N/A",
                "tax": "N/A",
                "total_amount": "N/A",
                "billing_date": "N/A",
                "description": text[:200]
            }

    # ---------------- RETRIEVAL ----------------

    def retrieve_context(self, query, image=None, k=3):
        
        text_results = self.store.text_store.similarity_search(query, k=k)

        image_results = []
        if image:
            img_vec = self.store.clip.embed_image(image)
            image_results = self.store.image_store.similarity_search_by_vector(img_vec, k=k)

        combined = []

        for doc in text_results:
            combined.append(doc.page_content)

        for doc in image_results:
            combined.append(doc.page_content)

        return combined

    # ---------------- GENERATION ----------------

    def generate_explanation(self, text, fields, context, query):

        prompt = f"""
        Vendor: {fields.get('vendor_name')}
        Amount: {fields.get('total_amount')}
        Date: {fields.get('billing_date')}

        Question: {query}

        Context:
        {context}

        Document:
        {text[:1000]}

        Explain clearly.
        """

        response = self.llm.invoke([
            SystemMessage(content="Financial assistant"),
            HumanMessage(content=prompt)
        ])

        return response.content

    # ---------------- MAIN PIPELINE ----------------

    def process_query(self, uploaded_file, query: str, file_type: str):
        from langchain_core.documents import Document
        from PIL import Image
        image = None

    # ---------------- 1. Extract text ----------------
        if file_type == "image":
            image = Image.open(uploaded_file)
            text = self.extract_text_from_image(image)

        elif file_type == "pdf":
            text = self.extract_text_from_pdf(uploaded_file.getvalue())
        
        else:
            return "Unsupported file", {}

    # ---------------- 2. Store TEXT ----------------
        text_doc = Document(page_content=text)
        self.store.text_store.add_documents([text_doc])

    # ---------------- 3. Store IMAGE (if available) ----------------
        if image:
            img_doc = Document(page_content="image_content")
            self.store.image_store.add_documents([img_doc],embeddings=[self.store.clip.embed_image(image)])

    # ---------------- 4. Extract fields ----------------
        fields = self.extract_financial_fields(text)

    # ---------------- 5. Multimodal retrieval ----------------
        context = self.retrieve_context(query, image=image)

    # ---------------- 6. Generate answer ----------------
        answer = self.generate_explanation(text, fields, context, query)

        return answer, fields

    def add_feedback(self, query, response, rating):
        print(f"Feedback: {rating}/5")