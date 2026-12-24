FROM node:24-slim AS frontend
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ .
RUN npm run build

FROM python:3.12-slim AS base
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY . .
COPY --from=frontend /frontend/dist ./frontend/dist
ENV API_HOST=0.0.0.0
RUN useradd --create-home --uid 10001 appuser && mkdir -p data && chown appuser data
USER 10001
CMD ["python", "main.py"]