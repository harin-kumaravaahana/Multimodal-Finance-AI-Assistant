# Multimodal Finance AI Assistant

A sophisticated AI-powered financial document processing system that leverages multimodal embeddings and Retrieval-Augmented Generation (RAG) to analyze, search, and extract information from financial documents including invoices, receipts, statements, and policies.

## About

This project provides an intelligent assistant for financial document management by combining text and image processing capabilities. Using advanced multimodal embeddings (CLIP for images and transformer-based text embeddings), the system can understand and retrieve information from both textual content and visual elements in financial documents. The RAG pipeline enables contextual question-answering about financial data, while automated information extraction pulls key details from receipts and invoices.

## Features

- **Multimodal Search**: Search across both text and images in financial documents
- **Document Ingestion**: Automatic processing of PDFs, images, and text documents
- **Information Extraction**: Extract key financial data from receipts and invoices (vendor, amounts, dates, line items)
- **Conversational AI**: Chat interface for asking questions about financial documents
- **Vector Database**: Persistent storage using ChromaDB for efficient retrieval
- **Web Interface**: User-friendly Streamlit application
- **Evaluation Framework**: Built-in RAGAS evaluation for pipeline performance assessment
- **OCR Integration**: Tesseract OCR for processing scanned documents and images

## Installation

### Prerequisites

- Python 3.8+
- Tesseract OCR (for Windows: download from https://github.com/UB-Mannheim/tesseract/wiki)
- Poppler (for PDF processing)

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd multimodal-finance-ai-assistant
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv finance-ai-env
   finance-ai-env\Scripts\activate  # On Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up environment variables:
   Create a `.env` file in the root directory and add your API keys:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

5. Configure Tesseract path (Windows):
   Update the path in `rag_pipeline.py` if Tesseract is installed in a different location:
   ```python
   pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
   ```

## Usage

### Web Application

1. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```

2. Open your browser to the provided URL (typically http://localhost:8501)

3. Upload financial documents (PDFs, images) or use the chat interface to ask questions

4. The system will automatically extract information and enable conversational queries

### Document Ingestion

To ingest new financial documents into the vector database:

```python
from ingest import DocumentIngestor

ingestor = DocumentIngestor()
ingestor.ingest_documents("./data")  # Directory containing financial documents
```

### Multimodal Search

Query the system with both text and images:

```python
from rag_pipeline import MultimodalRAGPipeline

pipeline = MultimodalRAGPipeline()
response = pipeline.query("What was the total amount on my recent invoice?")
```

### Information Extraction

Extract structured data from financial documents:

```python
from rag_pipeline import MultimodalRAGPipeline

pipeline = MultimodalRAGPipeline()
fields = pipeline.extract_financial_fields("path/to/receipt.pdf")
print(fields)  # Returns vendor, date, amounts, line items, etc.
```

## Project Structure

```
├── app.py                    # Streamlit web application
├── rag_pipeline.py           # Core multimodal RAG pipeline
├── ingest.py                 # Document ingestion and processing
├── multimodal_embeddings.py  # CLIP-based multimodal embeddings
├── evaluation.py             # RAGAS evaluation framework
├── requirements.txt          # Python dependencies
├── .env                      # Environment variables (not in repo)
├── chroma_db/               # Vector database storage
│   ├── text/                # Text embeddings store
│   └── image/               # Image embeddings store
└── data/                    # Financial documents directory
```

## Key Components

### Multimodal Embeddings
- **Text Embeddings**: BAAI/bge-base-en-v1.5 for high-quality text representation
- **Image Embeddings**: CLIP (Contrastive Language-Image Pretraining) for visual understanding
- **Joint Retrieval**: Combined text and image search capabilities

### RAG Pipeline
- **Document Processing**: PDF text extraction, OCR for images, text chunking
- **Vector Storage**: Separate ChromaDB collections for text and images
- **Context Retrieval**: Similarity-based retrieval with configurable parameters
- **LLM Integration**: Groq API for conversational responses

### Information Extraction
- **Financial Fields**: Vendor name, billing date, subtotal, line items
- **OCR Processing**: Tesseract integration for scanned documents
- **Structured Output**: JSON-formatted extraction results

## Configuration

### Environment Variables
- `GROQ_API_KEY`: API key for Groq LLM service

### Model Configuration
- **LLM**: Groq models (default: gpt-oss-120b)
- **Text Embeddings**: BAAI/bge-base-en-v1.5
- **Image Embeddings**: CLIP ViT-Base-Patch32
- **Chunk Size**: 1000 characters with 200 character overlap

### Database Settings
- **Persistence**: Local ChromaDB with disk persistence
- **Collections**: Separate stores for text and image embeddings

## Evaluation

The system includes comprehensive evaluation using RAGAS metrics:

```python
from evaluation import RAGEvaluator

evaluator = RAGEvaluator()
results = evaluator.evaluate_pipeline()
print(f"Faithfulness: {results['faithfulness']}")
print(f"Answer Relevancy: {results['answer_relevancy']}")
```

Metrics evaluated:
- **Faithfulness**: Factual consistency of answers
- **Answer Relevancy**: Relevance of responses to questions
- **Context Relevancy**: Relevance of retrieved context
- **Context Recall**: Coverage of relevant information

## Future Enhancements

- **Advanced OCR**: Integration with Google Cloud Vision or Azure Computer Vision
- **Multi-language Support**: Support for non-English financial documents
- **Real-time Processing**: Streaming document processing for large files
- **API Endpoints**: REST API for integration with other financial systems
- **Fine-tuned Models**: Domain-specific fine-tuning for financial document understanding
- **Batch Processing**: Parallel processing of multiple documents
- **Audit Trail**: Logging and tracking of all document processing activities
- **Security Features**: Encryption and access control for sensitive financial data

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with [LangChain](https://www.langchain.com/)
- Powered by [Groq](https://groq.com/) LLMs
- Multimodal embeddings using [CLIP](https://openai.com/research/clip/)
- Vector search using [ChromaDB](https://www.trychroma.com/)
- OCR powered by [Tesseract](https://github.com/tesseract-ocr/tesseract)
- Evaluation framework using [RAGAS](https://docs.ragas.io/)