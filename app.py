import streamlit as st
import json
import pandas as pd
import warnings
import os
from io import StringIO, BytesIO
from pump_extractor import GeminiTenderDocumentProcessor
import tempfile
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', module='transformers')

# Page configuration
st.set_page_config(
    page_title="Pump Details Extractor",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .pump-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .spec-item {
        padding: 0.5rem;
        margin: 0.25rem 0;
        background-color: #f8f9fa;
        border-radius: 0.25rem;
    }
    /* Make text in disabled text areas more readable */
    .stTextArea textarea[disabled] {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        opacity: 1 !important;
        background-color: #f8f9fa !important;
        font-size: 14px !important;
        line-height: 1.5 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'results' not in st.session_state:
    st.session_state.results = None
if 'processor' not in st.session_state:
    st.session_state.processor = None
if 'api_key' not in st.session_state:
    # Try to load from environment variable
    st.session_state.api_key = os.getenv('GOOGLE_API_KEY', '')

# Header
st.markdown('<h1 class="main-header">🔧 Pump Details Extractor</h1>', unsafe_allow_html=True)
st.markdown("""
    <p style="text-align: center; color: #666; font-size: 1.1rem;">
    Extract pump specifications using AI-powered semantic understanding and intelligent extraction
    </p>
""", unsafe_allow_html=True)

# Sidebar - Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Chunking strategy
    st.subheader("📄 Chunking Strategy")
    
    # Get defaults from environment
    default_strategy = os.getenv('DEFAULT_CHUNKING_STRATEGY', 'markdown')
    default_chunk_size = int(os.getenv('DEFAULT_CHUNK_SIZE', '1000'))
    default_overlap = int(os.getenv('DEFAULT_OVERLAP', '100'))
    default_threshold = float(os.getenv('DEFAULT_SEMANTIC_THRESHOLD', '0.3'))
    
    strategy_options = ['markdown', 'fixed', 'recursive']
    strategy_default_index = strategy_options.index(default_strategy) if default_strategy in strategy_options else 0
    
    chunking_strategy = st.selectbox(
        "Strategy",
        options=strategy_options,
        index=strategy_default_index,
        help="Chunking method to use"
    )
    
    if chunking_strategy == 'markdown':
        st.info("📝 Markdown-aware chunking respects document structure")
    elif chunking_strategy == 'fixed':
        st.info("📏 Fixed-size chunking with overlap")
    else:
        st.info("🔄 Recursive chunking tries multiple separators")
    
    st.subheader("Chunking Parameters")
    
    if chunking_strategy == 'markdown':
        chunk_size = st.slider(
            "Max Section Size (characters)",
            min_value=500,
            max_value=3000,
            value=default_chunk_size,
            step=100,
            help="Maximum size for markdown sections"
        )
    else:
        chunk_size = st.slider(
            "Chunk Size (characters)",
            min_value=200,
            max_value=1000,
            value=min(default_chunk_size, 1000),
            step=50,
            help="Fixed size of each text chunk"
        )
    
    if chunking_strategy != 'markdown':
        overlap = st.slider(
            "Overlap (characters)",
            min_value=0,
            max_value=300,
            value=default_overlap,
            step=25,
            help="Overlapping characters between chunks"
        )
    else:
        overlap = 0
        st.caption("ℹ️ Overlap not applicable for markdown-aware chunking")
    
    st.subheader("Search Parameters")
    semantic_threshold = st.slider(
        "Semantic Similarity Threshold",
        min_value=0.1,
        max_value=0.9,
        value=default_threshold,
        step=0.05,
        help="Minimum similarity score for semantic matching"
    )
    
    st.divider()
    
    st.subheader("📖 About")
    st.info("""
    **AI-Powered Extraction**
    
    - High-dimensional embeddings
    - Context-aware extraction
    - Multi-pump detection
    - Natural language understanding
    """)

# Main content area
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📤 Upload & Process", "📊 Results", "📋 Detailed View", "📦 All Chunks", "💾 Export"])

with tab1:
    st.markdown('<h2 class="sub-header">Upload Tender Document</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choose a Markdown file",
            type=['md', 'markdown', 'txt'],
            help="Upload your tender document in Markdown format"
        )
        
        if uploaded_file is not None:
            st.success(f"✅ File uploaded: {uploaded_file.name}")
            
            with st.expander("📄 Preview Document"):
                content = uploaded_file.getvalue().decode('utf-8')
                st.text_area("Document Content", content, height=300, disabled=True)
                st.caption(f"Document length: {len(content)} characters")
    
    with col2:
        st.info("""
        **AI Advantages:**
        - 🧠 Better context understanding
        - 🎯 Handles format variations
        - 🔄 Extracts multiple pumps
        - 📊 More accurate specifications
        """)
    
    st.divider()
    
    # Process button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        process_button = st.button(
            "🚀 Process Document",
            type="primary",
            use_container_width=True,
            disabled=(uploaded_file is None or not st.session_state.api_key)
        )
    
    if process_button and uploaded_file is not None and st.session_state.api_key:
        with st.spinner("🔄 Processing document... This may take a moment..."):
            try:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix='.md', mode='w', encoding='utf-8') as tmp_file:
                    content = uploaded_file.getvalue().decode('utf-8')
                    tmp_file.write(content)
                    tmp_file_path = tmp_file.name
                
                # Get models from environment
                embedding_model = os.getenv('GEMINI_EMBEDDING_MODEL', 'models/embedding-001')
                generation_model = os.getenv('GEMINI_GENERATION_MODEL', 'gemini-1.5-flash')
                
                # Initialize Gemini processor
                processor = GeminiTenderDocumentProcessor(
                    api_key=st.session_state.api_key,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    chunking_strategy=chunking_strategy,
                    embedding_model=embedding_model,
                    generation_model=generation_model,
                    semantic_threshold=semantic_threshold  # Pass the threshold from UI slider
                )
                
                # Process document
                results = processor.process_document(tmp_file_path)
                
                # Store in session state
                st.session_state.results = results
                st.session_state.processor = processor
                
                # Clean up temp file
                os.unlink(tmp_file_path)
                
                st.success("✅ Processing complete!")
                st.balloons()
                
            except Exception as e:
                st.error(f"❌ Error processing document: {str(e)}")
                st.exception(e)

with tab2:
    st.markdown('<h2 class="sub-header">Extraction Results</h2>', unsafe_allow_html=True)
    
    if st.session_state.results is None:
        st.info("👈 Please upload and process a document first")
    else:
        results = st.session_state.results
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="📄 Total Chunks",
                value=results['total_chunks']
            )
        
        with col2:
            st.metric(
                label="🔍 Pump-Related Chunks",
                value=results['pump_related_chunks']
            )
        
        with col3:
            st.metric(
                label="🔧 Pumps Extracted",
                value=len(results['extracted_pumps'])
            )
        
        with col4:
            detection_rate = (results['pump_related_chunks'] / results['total_chunks'] * 100) if results['total_chunks'] > 0 else 0
            st.metric(
                label="📊 Detection Rate",
                value=f"{detection_rate:.1f}%"
            )
        
        st.divider()
        
        # Pump details
        if len(results['extracted_pumps']) > 0:
            st.markdown('<h3 class="sub-header">🔧 Extracted Pump Details</h3>', unsafe_allow_html=True)
            
            for i, pump in enumerate(results['extracted_pumps'], 1):
                with st.container():
                    method_badge = "🤖 AI" if pump.get('extraction_method') == 'gemini' else "📝 Regex"
                    chunk_ids = pump.get('chunk_ids', [pump.get('chunk_id')])  # Handle both old and new format
                    chunk_ids_str = ', '.join(map(str, chunk_ids)) if isinstance(chunk_ids, list) else str(chunk_ids)
                    section_header = pump.get('section_header', 'N/A')
                    
                    st.markdown(f"""
                        <div class="pump-card">
                            <h4>Pump #{i} {method_badge}</h4>
                            <p><strong>Section:</strong> {section_header}</p>
                            <p><strong>Chunk IDs:</strong> {chunk_ids_str}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.markdown("**Specifications Found:**")
                        specs = pump['specifications']
                        
                        for spec_name, value in specs.items():
                            display_value = value if isinstance(value, str) else ', '.join(value) if isinstance(value, list) else str(value)
                            st.markdown(f"""
                                <div class="spec-item">
                                    <strong>{spec_name.replace('_', ' ').title()}:</strong><br>
                                    {display_value}
                                </div>
                            """, unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown("**Raw Text:**")
                        st.text_area(
                            f"Combined text from chunks {chunk_ids_str}",
                            pump['raw_text'],
                            height=500,
                            key=f"pump_{i}_text",
                            disabled=True
                        )
                    
                    st.divider()
        else:
            st.warning("⚠️ No pumps were extracted. Try adjusting the semantic threshold or check your document format.")

with tab3:
    st.markdown('<h2 class="sub-header">Detailed Chunk Analysis</h2>', unsafe_allow_html=True)
    
    if st.session_state.results is None:
        st.info("👈 Please upload and process a document first")
    else:
        results = st.session_state.results
        
        # Filter options
        col1, col2 = st.columns(2)
        with col1:
            show_only_pump_related = st.checkbox("Show only pump-related chunks", value=False)
        with col2:
            sort_by = st.selectbox(
                "Sort by",
                ["Chunk ID", "Keyword Count", "Semantic Score"]
            )
        
        # Prepare data
        chunks = results['tagged_chunks']
        
        if show_only_pump_related:
            chunks = [c for c in chunks if c['is_pump_related']]
        
        # Sort chunks
        if sort_by == "Keyword Count":
            chunks = sorted(chunks, key=lambda x: x.get('keyword_count', 0), reverse=True)
        elif sort_by == "Semantic Score":
            chunks = sorted(chunks, key=lambda x: x.get('semantic_score', 0), reverse=True)
        else:
            chunks = sorted(chunks, key=lambda x: x['id'])
        
        st.caption(f"Showing {len(chunks)} chunks")
        
        # Display chunks
        for chunk in chunks:
            with st.expander(
                f"Chunk {chunk['id']} - "
                f"Keywords: {chunk.get('keyword_count', 0)} | "
                f"Semantic: {chunk.get('semantic_score', 0):.3f} | "
                f"{'✅ Pump-Related' if chunk.get('is_pump_related') else '❌ Not Related'}"
            ):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown("**Chunk Text:**")
                    st.text_area(
                        "Content",
                        chunk['text'],
                        height=400,
                        key=f"chunk_{chunk['id']}_detail",
                        disabled=True
                    )
                
                with col2:
                    st.markdown("**Metadata:**")
                    metadata = {
                        "Chunk ID": chunk['id'],
                        "Position": f"{chunk['start_pos']}-{chunk['end_pos']}",
                        "Keyword Count": chunk.get('keyword_count', 0),
                        "Semantic Score (Gemini)": round(chunk.get('semantic_score', 0), 4),
                        "Has Keywords": chunk.get('has_pump_keywords', False),
                        "Semantic Match": chunk.get('is_pump_related_semantic', False),
                        "Is Pump Related": chunk.get('is_pump_related', False)
                    }
                    
                    if chunk.get('header'):
                        metadata["Header"] = chunk['header']
                        metadata["Header Level"] = chunk.get('header_level')
                    if chunk.get('element_types'):
                        metadata["Elements"] = ', '.join(chunk['element_types'])
                    if chunk.get('strategy'):
                        metadata["Strategy"] = chunk['strategy']
                    
                    st.json(metadata)
                    
                    if chunk.get('matched_keywords'):
                        st.markdown("**Matched Keywords:**")
                        st.write(", ".join(chunk['matched_keywords']))

with tab5:
    st.markdown('<h2 class="sub-header">Export Results</h2>', unsafe_allow_html=True)
    
    if st.session_state.results is None:
        st.info("👈 Please upload and process a document first")
    else:
        results = st.session_state.results
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📥 Download JSON")
            st.markdown("Complete results with all metadata")
            
            # Convert numpy types to Python native types for JSON serialization
            def convert_to_serializable(obj):
                """Convert numpy types to Python native types."""
                import numpy as np
                if isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                else:
                    return obj
            
            # Remove models_used from results before export
            export_results = {k: v for k, v in results.items() if k != 'models_used'}
            serializable_results = convert_to_serializable(export_results)
            json_str = json.dumps(serializable_results, indent=2, ensure_ascii=False)
            
            st.download_button(
                label="⬇️ Download JSON",
                data=json_str,
                file_name="pump_extraction_results.json",
                mime="application/json",
                use_container_width=True
            )
        
        with col2:
            st.subheader("📥 Download CSV")
            st.markdown("Pump specifications in tabular format")
            
            if len(results['extracted_pumps']) > 0:
                pump_data = []
                for i, pump in enumerate(results['extracted_pumps'], 1):
                    chunk_ids = pump.get('chunk_ids', [pump.get('chunk_id')])
                    chunk_ids_str = ', '.join(map(str, chunk_ids)) if isinstance(chunk_ids, list) else str(chunk_ids)
                    
                    row = {
                        'Pump_Number': i,
                        'Chunk_IDs': chunk_ids_str,
                        'Section_Header': pump.get('section_header', 'N/A'),
                        'Extraction_Method': pump.get('extraction_method', 'unknown')
                    }
                    
                    for spec_name, value in pump['specifications'].items():
                        row[spec_name] = value if isinstance(value, str) else ', '.join(value) if isinstance(value, list) else str(value)
                    
                    pump_data.append(row)
                
                df = pd.DataFrame(pump_data)
                csv = df.to_csv(index=False)
                
                st.download_button(
                    label="⬇️ Download CSV",
                    data=csv,
                    file_name="pump_specifications_gemini.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            else:
                st.warning("No pumps to export")
        
        st.divider()
        
        # Preview exports
        st.subheader("📋 Preview Exports")
        
        preview_tab1, preview_tab2 = st.tabs(["JSON Preview", "CSV Preview"])
        
        with preview_tab1:
            # Convert to serializable format for preview
            def convert_to_serializable(obj):
                """Convert numpy types to Python native types."""
                import numpy as np
                if isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                else:
                    return obj
            
            # Remove models_used from results before preview
            preview_results = {k: v for k, v in results.items() if k != 'models_used'}
            serializable_results = convert_to_serializable(preview_results)
            st.json(serializable_results)
        
        with preview_tab2:
            if len(results['extracted_pumps']) > 0:
                pump_data = []
                for i, pump in enumerate(results['extracted_pumps'], 1):
                    chunk_ids = pump.get('chunk_ids', [pump.get('chunk_id')])
                    chunk_ids_str = ', '.join(map(str, chunk_ids)) if isinstance(chunk_ids, list) else str(chunk_ids)
                    
                    row = {
                        'Pump_Number': i,
                        'Chunk_IDs': chunk_ids_str,
                        'Section_Header': pump.get('section_header', 'N/A'),
                        'Extraction_Method': pump.get('extraction_method', 'unknown')
                    }
                    for spec_name, value in pump['specifications'].items():
                        row[spec_name] = value if isinstance(value, str) else ', '.join(value) if isinstance(value, list) else str(value)
                    pump_data.append(row)
                
                df = pd.DataFrame(pump_data)
                st.dataframe(df, use_container_width=True)
            else:
                st.info("No data to preview")

with tab4:
    st.markdown('<h2 class="sub-header">All Chunks View</h2>', unsafe_allow_html=True)
    
    if st.session_state.results is None:
        st.info("👈 Please upload and process a document first")
    else:
        results = st.session_state.results
        all_chunks = results['tagged_chunks']
        
        # Filter and sort options
        col1, col2, col3 = st.columns(3)
        
        with col1:
            filter_option = st.selectbox(
                "Filter by",
                ["All Chunks", "Pump-Related Only", "Non-Pump Only", "Has Keywords", "High Semantic Score (≥0.7)"]
            )
        
        with col2:
            sort_option = st.selectbox(
                "Sort by",
                ["Chunk ID", "Semantic Score (High to Low)", "Semantic Score (Low to High)", "Keyword Count"]
            )
        
        with col3:
            display_format = st.selectbox(
                "Display Format",
                ["Table View", "Card View"]
            )
        
        # Apply filters
        filtered_chunks = all_chunks.copy()
        
        if filter_option == "Pump-Related Only":
            filtered_chunks = [c for c in filtered_chunks if c.get('is_pump_related', False)]
        elif filter_option == "Non-Pump Only":
            filtered_chunks = [c for c in filtered_chunks if not c.get('is_pump_related', False)]
        elif filter_option == "Has Keywords":
            filtered_chunks = [c for c in filtered_chunks if c.get('has_pump_keywords', False)]
        elif filter_option == "High Semantic Score (≥0.7)":
            filtered_chunks = [c for c in filtered_chunks if c.get('semantic_score', 0) >= 0.7]
        
        # Apply sorting
        if sort_option == "Chunk ID":
            filtered_chunks = sorted(filtered_chunks, key=lambda x: x['id'])
        elif sort_option == "Semantic Score (High to Low)":
            filtered_chunks = sorted(filtered_chunks, key=lambda x: x.get('semantic_score', 0), reverse=True)
        elif sort_option == "Semantic Score (Low to High)":
            filtered_chunks = sorted(filtered_chunks, key=lambda x: x.get('semantic_score', 0))
        elif sort_option == "Keyword Count":
            filtered_chunks = sorted(filtered_chunks, key=lambda x: x.get('keyword_count', 0), reverse=True)
        
        # Display summary
        st.markdown(f"**Showing {len(filtered_chunks)} of {len(all_chunks)} chunks**")
        
        # Statistics
        pump_related_count = sum(1 for c in filtered_chunks if c.get('is_pump_related', False))
        avg_semantic_score = sum(c.get('semantic_score', 0) for c in filtered_chunks) / len(filtered_chunks) if filtered_chunks else 0
        avg_keyword_count = sum(c.get('keyword_count', 0) for c in filtered_chunks) / len(filtered_chunks) if filtered_chunks else 0
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Pump-Related", pump_related_count)
        col2.metric("Avg Semantic Score", f"{avg_semantic_score:.3f}")
        col3.metric("Avg Keyword Count", f"{avg_keyword_count:.1f}")
        col4.metric("Total Filtered", len(filtered_chunks))
        
        st.divider()
        
        # Display chunks
        if display_format == "Table View":
            # Prepare data for table
            table_data = []
            for chunk in filtered_chunks:
                table_data.append({
                    'ID': chunk['id'],
                    'Position': f"{chunk['start_pos']}-{chunk['end_pos']}",
                    'Length': len(chunk['text']),
                    'Keywords': chunk.get('keyword_count', 0),
                    'Semantic': f"{chunk.get('semantic_score', 0):.3f}",
                    'Has Keywords': '✅' if chunk.get('has_pump_keywords', False) else '❌',
                    'Semantic Match': '✅' if chunk.get('is_pump_related_semantic', False) else '❌',
                    'Pump Related': '✅' if chunk.get('is_pump_related', False) else '❌',
                    'Header': chunk.get('header', 'N/A')[:50] + '...' if chunk.get('header') and len(chunk.get('header', '')) > 50 else chunk.get('header', 'N/A'),
                    'Strategy': chunk.get('strategy', 'N/A')
                })
            
            df = pd.DataFrame(table_data)
            
            # Color code the dataframe
            st.dataframe(
                df,
                use_container_width=True,
                height=400
            )
            
            # Download option
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Chunks as CSV",
                data=csv,
                file_name="all_chunks_analysis.csv",
                mime="text/csv"
            )
            
        else:  # Card View
            # Pagination
            chunks_per_page = 10
            total_pages = (len(filtered_chunks) + chunks_per_page - 1) // chunks_per_page
            
            if total_pages > 1:
                page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
                start_idx = (page - 1) * chunks_per_page
                end_idx = min(start_idx + chunks_per_page, len(filtered_chunks))
                page_chunks = filtered_chunks[start_idx:end_idx]
                st.caption(f"Showing chunks {start_idx + 1}-{end_idx} of {len(filtered_chunks)}")
            else:
                page_chunks = filtered_chunks
            
            for chunk in page_chunks:
                # Determine card color based on status
                if chunk.get('is_pump_related', False):
                    border_color = "#28a745"  # Green
                    bg_color = "#d4edda"
                elif chunk.get('has_pump_keywords', False):
                    border_color = "#ffc107"  # Yellow
                    bg_color = "#fff3cd"
                else:
                    border_color = "#e0e0e0"  # Gray
                    bg_color = "#ffffff"
                
                st.markdown(f"""
                    <div style="border: 2px solid {border_color}; background-color: {bg_color}; padding: 1rem; border-radius: 0.5rem; margin-bottom: 1rem;">
                        <h4 style="margin: 0 0 0.5rem 0;">Chunk #{chunk['id']}</h4>
                    </div>
                """, unsafe_allow_html=True)
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.markdown("**Metadata:**")
                    metadata = {
                        "Position": f"{chunk['start_pos']}-{chunk['end_pos']}",
                        "Length": f"{len(chunk['text'])} chars",
                        "Keyword Count": chunk.get('keyword_count', 0),
                        "Semantic Score": f"{chunk.get('semantic_score', 0):.4f}",
                        "Has Keywords": '✅ Yes' if chunk.get('has_pump_keywords', False) else '❌ No',
                        "Semantic Match": '✅ Yes' if chunk.get('is_pump_related_semantic', False) else '❌ No',
                        "Embedding Failed": '⚠️ Yes' if chunk.get('embedding_failed', False) else '✅ No',
                        "Is Pump Related": '✅ Yes' if chunk.get('is_pump_related', False) else '❌ No',
                    }
                    
                    if chunk.get('header'):
                        metadata["Header"] = chunk['header']
                        metadata["Header Level"] = chunk.get('header_level', 'N/A')
                    
                    if chunk.get('strategy'):
                        metadata["Strategy"] = chunk['strategy']
                    
                    if chunk.get('matched_keywords'):
                        metadata["Matched Keywords"] = ', '.join(chunk['matched_keywords'][:5])
                        if len(chunk['matched_keywords']) > 5:
                            metadata["Matched Keywords"] += f" (+{len(chunk['matched_keywords']) - 5} more)"
                    
                    for key, value in metadata.items():
                        st.markdown(f"**{key}:** {value}")
                
                with col2:
                    st.markdown("**Chunk Text:**")
                    st.text_area(
                        "Content",
                        chunk['text'],
                        height=400,
                        key=f"all_chunks_view_{chunk['id']}",
                        disabled=True,
                        label_visibility="collapsed"
                    )
                
                st.divider()

# Footer
st.divider()
st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p>🔧 Pump Details Extractor</p>
        <p style="font-size: 0.9rem;">AI-powered extraction • Context-aware analysis • Multiple pump support</p>
    </div>
""", unsafe_allow_html=True)
