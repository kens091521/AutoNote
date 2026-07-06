FROM nvidia/cuda:12.4.1-base-ubuntu22.04
RUN apt-get update && \
    apt-get install -y curl ca-certificates sudo && \
    rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://ollama.com/install.sh | bash
ENV PATH="/usr/local/bin:${PATH}"
EXPOSE 11434
CMD bash -c "ollama serve & sleep 3 && ollama pull llama3.1:8b && tail -f /dev/null"
