import streamlit as st
from PIL import Image
import pandas as pd
from datetime import datetime
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import pipeline
from rag_pipeline import MultimodalRAGPipeline
from ingest import DocumentIngestor

# Page configuration
st.set_page_config(
    page_title="Multimodal Finance AI Assistant",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .extraction-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .stButton > button {
        background-color: #667eea;
        color: white;
        border-radius: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'extracted_fields' not in st.session_state:
    st.session_state.extracted_fields = None
if 'initialized' not in st.session_state:
    st.session_state.initialized = False

def initialize_rag():
    """Initialize RAG pipeline and ingest documents"""
    with st.spinner("Initializing AI Assistant..."):
        try:
            # Check if chroma_db exists, if not create it
            if not os.path.exists("./chroma_db"):
                ingestor = DocumentIngestor()
                ingestor.ingest_documents()
            
            st.session_state.pipeline = MultimodalRAGPipeline()
            st.session_state.initialized = True
            return True
        except Exception as e:
            st.error(f"Initialization failed: {str(e)}")
            return False

def display_extracted_fields(fields: dict):
    """Display extracted financial fields in a nice format"""
    if not fields:
        st.warning("No fields extracted yet.")
        return
        
    st.markdown("### 📋 Extracted Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Vendor/Merchant:**")
        st.info(fields.get('vendor_name', 'N/A'))
        
        st.markdown("**Billing Date:**")
        st.info(fields.get('billing_date', 'N/A'))
        
        st.markdown("**Line Items:**")
        items = fields.get('line_items', [])
        if items and items != "N/A":
            for item in items[:3]:
                st.write(f"• {item}")
        else:
            st.write("No items extracted")
            
    with col2:
        st.markdown("**Subtotal:**")
        subtotal = fields.get('subtotal', 'N/A')
        st.info(f"${subtotal if subtotal != 'N/A' else 'N/A'}")
        
        st.markdown("**Tax:**")
        tax = fields.get('tax', 'N/A')
        st.info(f"${tax if tax != 'N/A' else 'N/A'}")
        
        st.markdown("**Total Amount:**")
        total = fields.get('total_amount', 'N/A')
        st.success(f"${total if total != 'N/A' else 'N/A'}")
        
    st.markdown("**Description:**")
    st.caption(fields.get('description', 'N/A')[:200])

def main():
    # Header
    st.markdown("""
        <div class="main-header">
            <h1 style="color: white; text-align: center;">💰 Multimodal Finance AI Assistant</h1>
            <p style="color: white; text-align: center;">Upload financial documents and get AI-powered explanations</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/financial-analytics.png", width=80)
        st.title("Finance AI Assistant")
        
        # Initialize button
        if st.button("🚀 Initialize Assistant", use_container_width=True):
            if initialize_rag():
                st.success("Assistant initialized successfully!")
            else:
                st.error("Failed to initialize assistant")
        
        if st.session_state.initialized:
            st.success("✅ Assistant Ready")
        
        st.divider()
        
        # Document upload
        st.subheader("📎 Upload Financial Document")
        uploaded_file = st.file_uploader(
            "Choose an image or PDF",
            type=['png', 'jpg', 'jpeg', 'pdf'],
            help="Upload credit card statements, invoices, or receipts"
        )
        
        if uploaded_file:
            file_type = "pdf" if uploaded_file.type == "application/pdf" else "image"
            st.success(f"✅ Uploaded: {uploaded_file.name}")
            
            # Display preview
            if file_type == "image":
                try:
                    image = Image.open(uploaded_file)
                    st.image(image, caption="Uploaded Document", use_column_width=True)
                except:
                    st.warning("Could not preview image")
        
        st.divider()
        
        # Info box
        st.info("💡 **Tips:**\n- Ask specific questions about charges\n- Upload clear images for better OCR\n- Check extracted fields for accuracy")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("💬 Ask About Your Transaction")
        
        # Query input
        user_query = st.text_area(
            "What would you like to know?",
            placeholder="E.g., Why was this charge deducted? Is this a legitimate charge? What subscription is this?",
            height=100
        )
        
        # Process button
        if st.button("🔍 Analyze Document", use_container_width=True):
            if not st.session_state.initialized:
                st.error("Please initialize the assistant first!")
            elif not uploaded_file:
                st.error("Please upload a document first!")
            elif not user_query:
                st.error("Please enter your question!")
            else:
                with st.spinner("Analyzing document..."):
                    try:
                        file_type = "pdf" if uploaded_file.type == "application/pdf" else "image"
                        explanation, fields = st.session_state.pipeline.process_query(
                            uploaded_file, user_query, file_type
                        )
                        
                        st.session_state.extracted_fields = fields
                        
                        # Display response
                        st.markdown("### 🤖 Assistant Response")
                        st.markdown(f"**Question:** {user_query}")
                        st.markdown("**Answer:**")
                        st.markdown(explanation)
                        
                        # Add to chat history
                        st.session_state.chat_history.append({
                            "question": user_query,
                            "answer": explanation,
                            "timestamp": datetime.now()
                        })
                        
                        # Feedback
                        st.markdown("### 📊 Was this helpful?")
                        col_fb1, col_fb2, col_fb3, col_fb4, col_fb5 = st.columns(5)
                        with col_fb1:
                            if st.button("⭐ 1"):
                                st.session_state.pipeline.add_feedback(user_query, explanation, 1)
                                st.success("Thanks for your feedback!")
                        with col_fb2:
                            if st.button("⭐⭐ 2"):
                                st.session_state.pipeline.add_feedback(user_query, explanation, 2)
                                st.success("Thanks for your feedback!")
                        with col_fb3:
                            if st.button("⭐⭐⭐ 3"):
                                st.session_state.pipeline.add_feedback(user_query, explanation, 3)
                                st.success("Thanks for your feedback!")
                        with col_fb4:
                            if st.button("⭐⭐⭐⭐ 4"):
                                st.session_state.pipeline.add_feedback(user_query, explanation, 4)
                                st.success("Thanks for your feedback!")
                        with col_fb5:
                            if st.button("⭐⭐⭐⭐⭐ 5"):
                                st.session_state.pipeline.add_feedback(user_query, explanation, 5)
                                st.success("Thanks for your feedback!")
                                
                    except Exception as e:
                        st.error(f"Error processing document: {str(e)}")
                        st.error("Please check if Tesseract is installed and GROQ API key is set.")
        
        # Chat history
        if st.session_state.chat_history:
            with st.expander("📜 Chat History"):
                for chat in reversed(st.session_state.chat_history[-5:]):
                    st.markdown(f"**Q:** {chat['question']}")
                    st.markdown(f"**A:** {chat['answer'][:200]}...")
                    st.caption(f"🕒 {chat['timestamp'].strftime('%Y-%m-%d %H:%M')}")
                    st.divider()
    
    with col2:
        # Display extracted fields if available
        if st.session_state.extracted_fields:
            display_extracted_fields(st.session_state.extracted_fields)
        
        # Quick questions
        st.markdown("### 🔍 Quick Questions")
        quick_questions = [
            "Why was this charge deducted?",
            "Is this a legitimate charge?",
            "What subscription does this relate to?",
            "When was this transaction?",
            "Can I get a refund for this?"
        ]
        
        for q in quick_questions:
            if st.button(q, key=q, use_container_width=True):
                # This would need a rerun mechanism
                st.info("Type this question in the text area above and click Analyze")

if __name__ == "__main__":
    # Check for GROQ API key
    if not os.getenv("GROQ_API_KEY"):
        st.warning("⚠️ GROQ_API_KEY not found in environment variables. Please set it in .env file")
        st.info("Create a .env file with: GROQ_API_KEY=your_key_here")
    
    main()