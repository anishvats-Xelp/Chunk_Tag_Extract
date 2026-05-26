@echo off
REM Pump Details Extractor - Setup Script for Windows
REM This script sets up the development environment

echo.
echo ========================================
echo Pump Details Extractor - Setup
echo ========================================
echo.

REM Check Python version
echo Checking Python version...
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher from https://www.python.org/
    pause
    exit /b 1
)

python --version
echo.

REM Create virtual environment
echo Creating virtual environment...
if exist ".venv" (
    echo Warning: Virtual environment already exists
    set /p RECREATE="Do you want to recreate it? (y/N): "
    if /i "%RECREATE%"=="y" (
        rmdir /s /q .venv
        python -m venv .venv
        echo Virtual environment recreated
    ) else (
        echo Using existing virtual environment
    )
) else (
    python -m venv .venv
    echo Virtual environment created
)
echo.

REM Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat
echo Virtual environment activated
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip >nul 2>&1
echo pip upgraded
echo.

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt
echo Dependencies installed
echo.

REM Setup environment file
echo Setting up environment variables...
if exist ".env" (
    echo Warning: .env file already exists
) else (
    copy .env.example .env >nul
    echo .env file created from template
    echo.
    echo IMPORTANT: Edit .env and add your Google API key!
    echo Get your API key from: https://makersuite.google.com/app/apikey
)
echo.

REM Create necessary directories
echo Creating directories...
if not exist "results" mkdir results
if not exist "docs" mkdir docs
echo Directories created
echo.

echo ========================================
echo Setup complete!
echo ========================================
echo.
echo Next steps:
echo   1. Edit .env and add your GOOGLE_API_KEY
echo   2. Activate the virtual environment: .venv\Scripts\activate
echo   3. Run the application: streamlit run app.py
echo.
echo To test the setup:
echo   python test_gemini_api.py
echo.
echo For more information, see README.md
echo.
pause
