# 🔬 VisionNet - Intelligent Image Classifier

<div align="center">

![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)
![Python](https://img.shields.io/badge/python-≥3.12-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57.0-FF4B4B.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

</div>

---

## ✨ Features

### 🎯 Core Capabilities
- **Real-time Image Classification** - Instant object recognition using MobileNetV2
- **Top-5 Predictions** - View the most likely classifications with confidence scores
- **Multi-format Support** - JPG, JPEG, PNG, WEBP formats supported

### 📊 Advanced Analytics
- **Confidence Score Visualization** - Interactive bar charts for prediction confidence
- **Distribution Analysis** - Donut chart showing prediction distribution
- **Radar Charts** - Visual comparison of top predictions
- **RGB Channel Histograms** - Color distribution analysis
- **Cumulative Confidence** - Track cumulative confidence across predictions

### 🎨 Modern UI
- **Dark/Light Theme Support** - Automatically adapts to your Streamlit theme
- **Responsive Design** - Works seamlessly on desktop and tablet
- **Animated Elements** - Smooth transitions and hover effects
- **Professional Typography** - Syne and Space Mono fonts

### 📈 Detailed Metrics
- Inference time measurement
- Confidence tier classification (Very High/High/Moderate/Low)
- Prediction entropy calculation
- Margin analysis between top predictions
- Image metadata extraction

---

## 🚀 Quick Start

### Prerequisites

- Python 3.12 or higher
- [uv](https://github.com/astral-sh/uv) package manager (recommended) or pip

### Installation with uv (Recommended)

```bash
# Clone the repository
git clone https://github.com/HasalKenula/vison_net.git
cd visionai

# Install dependencies with uv
uv sync

# Run the application
uv run streamlit run main.py
```

### Installation with pip


```bash
# Clone the repository
git clone https://github.com/yourusername/visionai.git
cd visionai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# Run the application
streamlit run main.py
```