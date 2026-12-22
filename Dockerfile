# Dashboard pages
FROM node:22-slim AS pages
WORKDIR /src/visualization/frontend
COPY visualization/frontend/package.json visualization/frontend/package-lock.json ./
RUN npm ci
COPY visualization/frontend ./
RUN npm run build

# OpenEnv server by default. For the dashboard:
#   docker run -p 8000:8000 stratos stratos serve --host 0.0.0.0
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PORT=7860 STRATOS_HOST=0.0.0.0
WORKDIR /app
COPY pyproject.toml README.md LICENSE openenv.yaml ./
COPY stratos ./stratos
COPY --from=pages /src/stratos/server/static ./stratos/server/static
RUN pip install --no-cache-dir ".[openenv,lab]" && useradd --create-home app && chown app /app
USER app
EXPOSE 7860 8000
CMD ["stratos-openenv"]
