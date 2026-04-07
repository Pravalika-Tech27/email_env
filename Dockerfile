FROM python:3.9-slim

WORKDIR /app

# Install uv for fast package management
RUN pip install uv

COPY pyproject.toml requirements.txt ./

# Attempt uv install if possible, otherwise pip install. We install requirements.txt with uv.
RUN uv pip install --system -r requirements.txt

# Copy everything
COPY . .

# Expose server port
EXPOSE 8000

# The OpenEnv convention requires this to run
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
