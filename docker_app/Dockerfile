
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV STREAMLIT_SERVER_HEADLESS=true

# Install required system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl unzip libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.11.0 torchvision==0.26.0

# Install application dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY app.py .

# Download pretrained model weights from GitHub LFS
RUN curl -fL \
    "https://media.githubusercontent.com/media/rabiaasif294/Object-Detection-Segmentation/add-week3-docker-app/docker_app/model_weights.zip" \
    -o model_weights.zip \
    && unzip model_weights.zip -d /app \
    && rm model_weights.zip

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
