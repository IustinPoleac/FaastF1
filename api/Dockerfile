# syntax=docker/dockerfile:1
# Lightweight API image — XGBoost + FastAPI only, no Streamlit or torch.
# Built from project root: docker build -f api/Dockerfile -t faastf1-api .

ARG PYTHON_VERSION=3.13.7
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

ARG UID=10001
RUN adduser \
    --disabled-password \
    --gecos "" \
    --home "/nonexistent" \
    --shell "/sbin/nologin" \
    --no-create-home \
    --uid "${UID}" \
    appuser

RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=api/requirements.txt,target=requirements.txt \
    python -m pip install -r requirements.txt

USER appuser

# Copy only what the API needs — avoids pulling in node_modules, playwright, etc.
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser api/ ./api/
# Model artifacts live in src/models/; mount or copy them at deploy time.
# In compose.yaml they are volume-mounted so a retrain doesn't require a rebuild.

EXPOSE 8001

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8001"]
