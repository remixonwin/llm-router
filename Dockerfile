FROM python:3.12-slim

# Install required system packages
RUN apt-get update && \
    apt-get install -y curl vim libgl1 libglib2.0-0 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install uv 
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

ENV PATH="/root/.local/bin:$PATH"

WORKDIR /app

# Copy only dependency files first for better layer caching
COPY pyproject.toml uv.lock ./

# Create venv and install dependencies
RUN uv venv --seed .venv

# Set torch to use CPU-only index before syncing
RUN uv config set override-dependencies.torch.index-url https://download.pytorch.org/whl/cpu

RUN uv sync --prerelease=allow

# Copy the entire application code including pre-trained model artifacts
COPY . .


# Install project as editable (CPU-only)
RUN uv pip install --no-cache-dir .

# Expose port
EXPOSE 8001


# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8001/health || exit 1

CMD ["uv", "run", "nat", "serve", "--config_file", "config.yml", "--host", "0.0.0.0", "--port", "8001"]
