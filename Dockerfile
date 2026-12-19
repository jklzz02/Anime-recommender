FROM python:3.12-slim
WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Data layer only
COPY loader/ ./loader/
RUN python ./loader/embeddings_loader.py

# Application layer
COPY . .

EXPOSE 8000
CMD ["python", "main.py"]