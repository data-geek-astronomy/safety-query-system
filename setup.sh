#!/bin/bash
# One-time setup script for Safety Query System
set -e

echo "=========================================="
echo " Safety Procedures Query System – Setup"
echo "=========================================="

# 1. Create virtual environment
echo ""
echo "1. Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
echo ""
echo "2. Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# 3. Copy .env file
if [ ! -f .env ]; then
  cp .env.example .env
  echo ""
  echo "3. Created .env file from template."
  echo "   >> IMPORTANT: Edit .env and add your GEMINI_API_KEY <<"
else
  echo ""
  echo "3. .env file already exists. Skipping."
fi

echo ""
echo "=========================================="
echo " Setup complete!"
echo ""
echo " Next steps:"
echo " 1. Edit .env and set GEMINI_API_KEY=your_key"
echo "    Get a free key at: https://aistudio.google.com"
echo ""
echo " 2. (Optional) Index sample documents:"
echo "    source venv/bin/activate"
echo "    python load_sample_docs.py --api-key YOUR_KEY"
echo ""
echo " 3. Launch the app:"
echo "    streamlit run app.py"
echo "=========================================="
