# ---- AUTO MACHINE LEARNING ENVIRONMENT SETUP ----

Write-Host "🔧 Setting PowerShell Execution Policy..."
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy Bypass -Force

Write-Host "🐍 Checking Python installation..."
python --version
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Python not found. Install Python 3.10 or 3.11!"
    exit
}

Write-Host "📦 Creating virtual environment: ml_env"
python -m venv ml_env

Write-Host "⚡ Activating virtual environment..."
.\ml_env\Scripts\activate

Write-Host "⬆ Upgrading pip..."
python -m pip install --upgrade pip

Write-Host "📥 Installing TensorFlow 2.16..."
pip install tensorflow==2.16.1

Write-Host "📥 Installing common ML packages..."
pip install numpy pandas matplotlib scikit-learn opencv-python

Write-Host "🎉 Setup Completed Successfully!"
