FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Optional environment variable for Ollama endpoint
ENV OLLAMA_HOST=http://ollama:11434

CMD ["python", "cli_chat.py"]
