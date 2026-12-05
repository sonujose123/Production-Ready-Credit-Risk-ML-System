FROM python:3.12-slim
# Start from a small official image that already contains Python 3.12

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
# Install a Linux system library that XGBoost needs (the Linux version of the "libomp" we installed on your Mac)

WORKDIR /app
# Work inside a folder called /app in the image

COPY requirements.txt .
# Copy only the requirements file first, so Docker can reuse the installed libraries when only your code changes

RUN pip install --no-cache-dir -r requirements.txt
# Install the pinned libraries; --no-cache-dir keeps the image small

COPY src ./src
COPY app ./app
COPY models ./models
# Copy in your code, the UI, and the trained model (nothing else, so notebooks and data stay out)

EXPOSE 8000
# Documents that the app listens on port 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
# The start command. 0.0.0.0 lets outside traffic in; Render sets $PORT, and 8000 is used if it isn't set