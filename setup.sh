#!/bin/bash

# Pump Details Extractor - Setup Script
# This script sets up the development environment

set -e  # Exit on error

echo "🔧 Pump Details Extractor - Setup"
echo "=================================="
echo ""

# Check Python version
echo "📋 Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "   Found Python $python_version"

# Check if Python 3.8+
required_version="3.8"
if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ Error: Python 3.8 or higher is required"
    exit 1
fi
echo "   ✅ Python version is compatible"
echo ""

# Create virtual environment
echo "🐍 Creating virtual environment..."
if [ -d ".venv" ]; then
    echo "   ⚠️  Virtual environment already exists"
    read -p "   Do you want to recreate it? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf .venv
        python3 -m venv .venv
        echo "   ✅ Virtual environment recreated"
    else
        echo "   ℹ️  Using existing virtual environment"
    fi
else
    python3 -m venv .venv
    echo "   ✅ Virtual environment created"
fi
echo ""

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source .venv/bin/activate
echo "   ✅ Virtual environment activated"
echo ""

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1
echo "   ✅ pip upgraded"
echo ""

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r requirements.txt
echo "   ✅ Dependencies installed"
echo ""

# Setup environment file
echo "⚙️  Setting up environment variables..."
if [ -f ".env" ]; then
    echo "   ⚠️  .env file already exists"
else
    cp .env.example .env
    echo "   ✅ .env file created from template"
    echo ""
    echo "   ⚠️  IMPORTANT: Edit .env and add your Google API key!"
    echo "   Get your API key from: https://makersuite.google.com/app/apikey"
fi
echo ""

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p results
mkdir -p docs
echo "   ✅ Directories created"
echo ""

echo "✅ Setup complete!"
echo ""
echo "📝 Next steps:"
echo "   1. Edit .env and add your GOOGLE_API_KEY"
echo "   2. Activate the virtual environment: source .venv/bin/activate"
echo "   3. Run the application: streamlit run app.py"
echo ""
echo "🧪 To test the setup:"
echo "   python test_gemini_api.py"
echo ""
echo "📖 For more information, see README.md"
echo ""
