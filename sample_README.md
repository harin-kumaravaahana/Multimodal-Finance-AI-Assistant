# Template-Driven Document Processor

A sophisticated AI-powered document processing system that automatically formats documents based on user-provided templates. Leveraging Retrieval-Augmented Generation (RAG) and Large Language Models (LLMs), this tool ensures consistent document formatting while preserving the structure and style of reference templates.

## About

This project achieves automated document formatting by learning from template documents and applying their structure, style, and formatting rules to new content. It uses advanced AI techniques to understand document layouts, extract formatting patterns, and generate professionally formatted output documents that match the template's appearance and structure. Whether you're processing reports, contracts, or any structured documents, this tool maintains consistency across multiple documents while adapting to new content intelligently.

## Features

- **Template-Based Formatting**: Upload a template document and apply its formatting to new content
- **Multiple File Formats**: Supports PDF, DOCX, and TXT files
- **AI-Powered Processing**: Uses advanced LLMs for intelligent content adaptation
- **RAG Integration**: Retrieves relevant context from templates using vector similarity search
- **Web Interface**: User-friendly Streamlit web application for easy interaction
- **Flexible Input**: Accept files or direct text input for source content
- **Custom Instructions**: Provide specific formatting guidelines for tailored results

## Installation

### Prerequisites

- Python 3.11.5
- Conda (recommended for environment management)

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd template-driven-document-processor
   ```

2. Create and activate a conda environment:
   ```bash
   conda create -n doc-processor python=3.11.5
   conda activate doc-processor
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up environment variables:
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

3. Upload a template document

4. Provide source content (upload file or paste text)

5. Add optional formatting instructions

6. Click "Start Auto Formatting" to process

### Programmatic Usage

To run the core functionality programmatically:

```python
from main import run_autoformatter

# Process documents
output_path, formatted_text = run_autoformatter(
    template_file="path/to/template.docx",
    source_input="path/to/source.pdf",  # or text string
    instruction="Apply consistent formatting"
)
```

### Output

The system generates formatted documents that match the template's structure and style. Output includes:

- **Formatted Document**: A new file (PDF/DOCX/TXT) with the source content formatted according to the template
- **Formatted Text**: The processed text content returned programmatically
- **Output Path**: File path where the generated document is saved (in the `outputs/` directory)

The output preserves the template's formatting elements such as headers, fonts, spacing, and layout while adapting the new content appropriately.

### Running Individual Files

- `main.py`: Contains the core `run_autoformatter` function for document processing
- `app.py`: Streamlit web application for interactive use
- Run with: `python main.py` (though it's designed as a module, not standalone script)

## Configuration

### LLM Configuration

Configure the language model in `config/llm.py`:
- Adjust temperature for creativity vs. consistency
- Switch between different LLM providers
- Modify model parameters

### Vector Store Settings

Customize RAG settings in `rag/vectorstore.py`:
- Choose embedding models
- Adjust chunk sizes
- Configure similarity thresholds

### Processing Parameters

Modify processing behavior in `main.py`:
- Change retrieval parameters (k value)
- Adjust text chunking strategies
- Customize output generation

## Project Structure

```
├── app.py                 # Streamlit web application for user interface
├── main.py                # Core processing logic and main autoformatter function
├── requirements.txt       # Python dependencies and package versions
├── .env                   # Environment variables (API keys, not in repo)
├── outputs/               # Directory where generated formatted documents are saved
├── chain/                 # LangChain components for AI processing
│   └── formatter_chain.py # Defines the AI chain for document formatting
├── config/                # Configuration modules
│   └── llm.py             # Language model configuration and loading
├── processor/             # Document processing utilities
│   ├── generator.py       # Handles document generation and output creation
│   └── parser.py          # Parses input documents (PDF, DOCX, TXT)
├── rag/                   # Retrieval-Augmented Generation components
│   ├── retriever.py       # Creates retrievers for context retrieval from templates
│   └── vectorstore.py     # Manages vector database for template chunks
└── utils/                 # Utility functions
    └── chunker.py         # Text chunking utilities for processing large documents
```

## Future Enhancements

While the current system provides solid document formatting capabilities, there are several areas for improvement to achieve more perfect output:

- **Enhanced Template Analysis**: Improve template parsing to better capture complex formatting elements like tables, images, and multi-column layouts
- **Advanced AI Models**: Integrate more sophisticated LLMs or fine-tuned models specifically for document formatting tasks
- **Visual Layout Preservation**: Better handling of visual elements, spacing, and layout structures that go beyond text formatting
- **Multi-Template Support**: Allow combining multiple templates or learning from a collection of similar documents
- **Quality Metrics**: Implement automated evaluation metrics to measure formatting accuracy and consistency
- **Batch Processing**: Support for processing multiple documents simultaneously
- **Custom Formatting Rules**: More granular control over specific formatting preferences and style guides
- **Real-time Preview**: Add preview functionality to see formatting changes before final output generation
- **Error Handling**: Better detection and correction of formatting inconsistencies or errors in output
- **Performance Optimization**: Reduce processing time for large documents and improve memory efficiency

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
- Vector search using [FAISS](https://github.com/facebookresearch/faiss)
- Web interface with [Streamlit](https://streamlit.io/)</content>
<parameter name="filePath">d:/Template-Driven Document Processor/README.md