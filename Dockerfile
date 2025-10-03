# Dockerfile
# Minimal CUDA-enabled PyTorch runtime; switch to cpu image if needed
FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

WORKDIR /app

# Install deps first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project
COPY . .

# By default, run a short smoke training (override in `docker run` for real training)
CMD ["python", "train.py", "--data-dir", "data", "--epochs", "1", "--batch-size", "4"]
