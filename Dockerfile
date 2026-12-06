# Untested starting point for the SpeedLens API. Weights download on first run (needs download.openmmlab.com).
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-api.txt
COPY sprintlab sprintlab
COPY speedlens_api speedlens_api
ENV SPEEDLENS_DATA=/data
EXPOSE 8000
CMD ["uvicorn", "speedlens_api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
