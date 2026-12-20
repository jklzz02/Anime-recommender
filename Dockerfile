FROM alpine:3.18
WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN apk add --no-cache python3 py-pip curl\
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Data layer only
COPY loader/ ./loader/
RUN python3 ./loader/embeddings_loader.py

# Application layer
COPY . .

EXPOSE 8000
CMD ["python3", "main.py"]