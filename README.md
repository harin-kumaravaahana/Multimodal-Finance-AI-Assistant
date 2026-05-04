# Multimodal Finance AI Assistant

A sophisticated AI-powered financial document analysis system that processes multimodal content (text and images) from invoices, receipts, and financial statements. Leveraging Retrieval-Augmented Generation (RAG) and multimodal embeddings, this tool provides intelligent Q&A capabilities and automated field extraction from financial documents.

## About

This project achieves comprehensive financial document understanding by combining text analysis with image processing capabilities. It uses advanced multimodal embeddings (CLIP for images, transformer-based text embeddings) and RAG techniques to enable natural language queries about financial documents. Whether you're analyzing invoices, receipts, or complex financial statements, this assistant can extract key information, answer questions, and provide insights from both textual and visual content in your documents.

## Features

- **Multimodal Processing**: Handles both text and images from financial documents
- **Intelligent Q&A**: Natural language queries about document content using RAG
- **Automated Field Extraction**: Extracts key financial information (vendors, amounts, dates, line items)
- **Document Ingestion**: Supports PDF and text file processing with OCR capabilities
- **Vector Search**: Dual vector stores for text and image content using ChromaDB
- **Web Interface**: User-friendly Streamlit web application for easy interaction
- **Flexible Input**: Upload documents or ask questions directly
- **Performance Evaluation**: Built-in evaluation using RAGAS metrics
- **Memory Integration**: Conversation history and context preservation

## Installation

### Prerequisites

- Python 3.11.5
- Conda (recommended for environment management)
- Tesseract OCR (for image text extraction)

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd multimodal-finance-ai-assistant
   ```

2. Create and activate a conda environment:
   ```bash
   conda create -n finance-assistant python=3.11.5
   conda activate finance-assistant
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Install Tesseract OCR:
   - Download from: https://github.com/UB-Mannheim/tesseract/wiki
   - Install to default location (usually `C:\Program Files\Tesseract-OCR\tesseract.exe`)
   - Update the path in `rag_pipeline.py` if installed elsewhere

5. Set up environment variables:
   Create a `.env` file in the root directory and add your API keys:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

## Usage

### Web Application

1. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```

2. Open your browser to the provided URL (typically http://localhost:8501)

3. Upload financial documents (PDFs, images) or place them in the `data/` directory

4. Ask questions about your documents or view extracted information

5. The assistant will process multimodal content and provide relevant answers

### Programmatic Usage

To run the core functionality programmatically:

```python
from rag_pipeline import MultimodalRAGPipeline
from ingest import DocumentIngestor

# Initialize the pipeline
pipeline = MultimodalRAGPipeline()

# Ingest documents (first time setup)
ingestor = DocumentIngestor()
ingestor.ingest_documents()

# Ask questions
response = pipeline.query("What is the total amount on the invoice?")
print(response)
```

### Output

The system provides comprehensive analysis of financial documents:

- **Q&A Responses**: Natural language answers to queries about document content
- **Field Extraction**: Structured extraction of financial data (vendors, amounts, dates, items)
- **Multimodal Insights**: Analysis combining text and visual information
- **Conversation History**: Maintained context for follow-up questions

### Running Individual Components

- `app.py`: Streamlit web application for interactive use
- `rag_pipeline.py`: Core multimodal RAG pipeline implementation
- `ingest.py`: Document ingestion and preprocessing
- `multimodal_embeddings.py`: CLIP-based multimodal embedding generation
- `evaluation.py`: RAGAS-based performance evaluation

## Configuration

### LLM Configuration

Configure the language model in the pipeline initialization:
- Uses Groq API with GPT models
- Adjustable temperature and parameters in `rag_pipeline.py`

### Embedding Settings

Customize embedding models in `multimodal_embeddings.py` and `rag_pipeline.py`:
- Text embeddings: BAAI/bge-base-en-v1.5
- Image embeddings: OpenAI CLIP ViT-Base
- Configurable device (CPU/GPU)

### Vector Store Configuration

Vector stores are configured in `rag_pipeline.py`:
- Separate stores for text and images
- Persistence directory: `./chroma_db`
- Chunk size and overlap settings in `ingest.py`

## Project Structure

```
├── app.py                    # Streamlit web application for user interface
├── rag_pipeline.py           # Core multimodal RAG pipeline implementation
├── ingest.py                 # Document ingestion and preprocessing utilities
├── multimodal_embeddings.py  # CLIP-based multimodal embedding generation
├── evaluation.py             # RAGAS-based performance evaluation
├── requirements.txt          # Python dependencies and package versions
├── .env                      # Environment variables (API keys, not in repo)
├── chroma_db/                # Vector database storage
│   ├── text/                 # Text embeddings store
│   └── image/                # Image embeddings store
├── data/                     # Directory for financial documents
└── README.md                 # Project documentation
```

## Future Enhancements

While the current system provides solid multimodal financial document analysis, there are several areas for improvement:

- **Enhanced OCR**: Improve text extraction from complex document layouts and handwritten text
- **Advanced Multimodal Fusion**: Better integration of text and image understanding for complex documents
- **Financial-Specific Models**: Fine-tuned models for financial document understanding
- **Batch Processing**: Support for processing multiple documents simultaneously
- **Real-time Processing**: Live document analysis and streaming responses
- **Multi-language Support**: Extend beyond English financial documents
- **Integration APIs**: REST APIs for integration with financial systems
- **Audit Trail**: Detailed logging and traceability of AI decisions
- **Performance Optimization**: Reduce latency for large document sets
- **Custom Field Extraction**: User-defined extraction templates for specific document types
- **Visualization**: Charts and graphs for financial data insights
- **Security Features**: Document encryption and access control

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
- Text embeddings from [BAAI](https://huggingface.co/BAAI/bge-base-en-v1.5)
- Vector search using [ChromaDB](https://www.trychroma.com/)
- Web interface with [Streamlit](https://streamlit.io/)
- OCR powered by [Tesseract](https://github.com/tesseract-ocr/tesseract)
- Evaluation using [RAGAS](https://docs.ragas.io/)