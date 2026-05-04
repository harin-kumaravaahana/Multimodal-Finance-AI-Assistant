import os
import shutil
from typing import List, Dict
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import streamlit as st

class DocumentIngestor:
    """Handles document ingestion into vector database"""
    
    def __init__(self, persist_directory="./chroma_db"):
        self.persist_directory = persist_directory
        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={'device': 'cpu'}
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )
        
    def load_financial_documents(self, directory_path: str = "./data") -> List[Document]:
        """Load financial documents like invoices, policies, statements"""
        documents = []
        
        if not os.path.exists(directory_path):
            os.makedirs(directory_path)
            # Create sample documents
            self._create_sample_documents(directory_path)
        
        for file_path in Path(directory_path).rglob("*"):
            if file_path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(file_path))
                documents.extend(loader.load())
            elif file_path.suffix.lower() == ".txt":
                loader = TextLoader(str(file_path))
                documents.extend(loader.load())
        print("DEBUG → Loaded documents:", len(documents))
        for i, doc in enumerate(documents):
            print(f"Doc {i}:", doc.metadata)
                
        return documents
    
    def _create_sample_documents(self, directory_path: str):
        """Create sample financial policies and context documents"""
        
        # Sample billing policy
        billing_policy = """
        COMPANY BILLING POLICY
        
        1. Subscription Charges:
           - Monthly subscription: $29.99/month
           - Annual subscription: $299.99/year
           - Enterprise plans: Custom pricing
        
        2. One-time Charges:
           - Setup fee: $49.99
           - Implementation fee: $199.99
           - Training fee: $99.99 per session
        
        3. Recurring Charges:
           - Support plan: $19.99/month
           - Cloud storage: $0.10/GB/month
           - API calls: $0.001 per request
        
        4. Common Deductions:
           - Late payment fee: $25.00
           - Over-limit fee: $35.00
           - Returned payment fee: $30.00
           - Foreign transaction fee: 3% of transaction
        
        5. Refund Policy:
           - Full refund within 30 days
           - Prorated refund after 30 days
           - No refund after 90 days
        """
        
        # Sample invoice context
        invoice_context = """
        INVOICE REFERENCE GUIDE
        
        Common Invoice Line Items:
        - SAAS-2024-001: Software subscription, monthly recurring
        - DEV-2024-045: Development services, hourly billing
        - CLOUD-2024-123: Cloud infrastructure usage
        - SUPPORT-2024-089: Premium support package
        - SETUP-2024-056: One-time implementation fee
        
        Tax Information:
        - GST/HST: 13% (Canada)
        - VAT: 20% (UK/Europe)
        - Sales Tax: Varies by state (US)
        
        Payment Terms:
        - Net 30: Payment due in 30 days
        - Net 15: Payment due in 15 days
        - Due on receipt: Immediate payment required
        """
        
        # Save sample documents
        with open(os.path.join(directory_path, "billing_policy.txt"), "w") as f:
            f.write(billing_policy)
        with open(os.path.join(directory_path, "invoice_reference.txt"), "w") as f:
            f.write(invoice_context)
    
    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """Create or update vector store with documents"""
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)
            
        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        return vector_store
    
    def ingest_documents(self):
        """Main ingestion pipeline"""
        print("Loading documents...")
        documents = self.load_financial_documents()
        
        print(f"Splitting {len(documents)} documents into chunks...")
        if not documents:
            raise ValueError("No documents found in ./data folder")
        chunks = self.text_splitter.split_documents(documents)
        if not chunks:
            raise ValueError("Document splitting produced 0 chunks")
        
        print(f"Creating vector store with {len(chunks)} chunks...")
        vector_store = self.create_vector_store(chunks)
        
        print("Ingestion complete!")
        return vector_store

if __name__ == "__main__":
    ingestor = DocumentIngestor()
    ingestor.ingest_documents()