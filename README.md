# 🔧 Pump Details Extractor

An intelligent document processing system that extracts pump specifications from tender documents using Google Gemini AI for semantic understanding and natural language processing.

## ✨ Features

- **📄 Markdown-Aware Chunking**: Respects document structure (headers, sections, subsections)
- **🔍 Dual Tagging System**: 
  - Keyword-based search for quick filtering
  - Semantic search using Gemini embeddings for context understanding
- **🤖 AI-Powered Extraction**: Uses Google Gemini to extract pump specifications with natural language understanding
- **📊 Smart Grouping**: Automatically groups consecutive chunks from the same section to avoid duplicate extractions
- **🎯 High Precision**: AND logic requiring both keyword match and semantic similarity (threshold: 0.8)
- **💻 Interactive Web UI**: Built with Streamlit for easy document upload and results visualization

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Google Gemini API key ([Get one here](https://makersuite.google.com/app/apikey))

### Installation

See [Quick Start Guide](docs/QUICKSTART.md) for detailed instructions.

**Quick Setup:**

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/pump-extractor.git
cd pump-extractor
```

2. **Create virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment variables**
```bash
cp .env.example .env
# Edit .env and add your Google API key
```

5. **Run the application**
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📋 Configuration

Edit `.env` file to customize:

```env
# Required
GOOGLE_API_KEY=your_api_key_here

# Optional - Model Configuration
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
GEMINI_GENERATION_MODEL=models/gemini-2.5-flash

# Optional - Chunking Configuration
DEFAULT_CHUNK_SIZE=1000
DEFAULT_OVERLAP=100
DEFAULT_CHUNKING_STRATEGY=markdown

# Optional - Semantic Search Configuration
DEFAULT_SEMANTIC_THRESHOLD=0.8
```

## 🎯 How It Works

### 1. Document Chunking
- Uses markdown-aware chunking to respect document structure
- Preserves headers, sections, and subsections
- Configurable chunk size and strategy

### 2. Chunk Tagging
Chunks are tagged as pump-related using **AND logic**:
- ✅ Contains pump-related keywords (unique count)
- ✅ Semantic similarity score ≥ 0.8 (Gemini embeddings)
- ✅ Embedding generation succeeded

### 3. Smart Grouping
- Groups consecutive chunks from the same section
- Respects header levels (## vs ###)
- Prevents duplicate pump extractions

### 4. AI Extraction
- Gemini analyzes combined text from grouped chunks
- Extracts 7 core parameters with units
- Handles multiple pumps in the same section

## 📊 Extracted Parameters

| Parameter | Description | Example |
|-----------|-------------|---------|
| `flow_rate` | Flow rate/discharge/capacity | "500 GPM", "200 LPM" |
| `head` | Pressure head | "150 ft", "45 m" |
| `power` | Motor power | "50 HP", "37 kW" |
| `speed` | Rotational speed | "1750 RPM" |
| `pump_type` | Type of pump | "centrifugal", "submersible" |
| `quantity` | Number of units | "2", "3" |
| `size` | Diameter/size | "6 inch", "150 mm" |

## 🖥️ User Interface

### Tabs

1. **📤 Upload & Process**: Upload markdown tender documents
2. **📊 Results**: View extracted pump specifications
3. **📋 Detailed View**: Inspect individual chunks (expandable)
4. **📦 All Chunks**: Comprehensive view with filtering and sorting
5. **💾 Export**: Download results as JSON or CSV

### All Chunks Tab Features

- **Filters**: All Chunks, Pump-Related Only, Non-Pump Only, Has Keywords, High Semantic Score
- **Sorting**: Chunk ID, Semantic Score, Keyword Count
- **Views**: Table View (with CSV export) or Card View (paginated)
- **Statistics**: Real-time metrics on chunks and tagging

## 📁 Project Structure

```
pump-extractor/
├── app.py                          # Streamlit web application
├── pump_extractor.py               # Core extraction logic
├── chunking_strategies.py          # Chunking implementations
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variables template
├── .gitignore                      # Git ignore rules
├── README.md                       # This file
├── example_tender_document.md      # Sample document
└── .streamlit/
    └── config.toml                 # Streamlit configuration
```

## 🔧 Development

### Running Tests

```bash
# Test Gemini API connection
python test_gemini_api.py

# Test generation model
python test_generation_model.py

# List available models
python list_models.py
```

### Command Line Usage

```bash
python pump_extractor.py
```

Edit the `main()` function in `pump_extractor.py` to process your document.

## 📝 Keywords Used for Tagging

The system uses 22 pump-related keywords (unique count):

**General Terms**: pump, pumps, pumping, centrifugal, submersible

**Technical Specs**: flow rate, discharge, suction, impeller, motor, head, pressure

**Units**: gpm, lpm, hp, kw, rpm

**Components**: volute, seal, bearing, shaft, casing

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](docs/CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Powered by [Google Gemini](https://ai.google.dev/)
- Built with [Streamlit](https://streamlit.io/)
- Uses [scikit-learn](https://scikit-learn.org/) for similarity calculations

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**Note**: This tool is designed for tender document analysis. Ensure you have the necessary permissions to process your documents.
