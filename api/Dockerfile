# syntax=docker/dockerfile:1
# Lightweight API image — XGBoost + FastAPI only, no Streamlit.
# Built from project root: docker build -f api/Dockerfile -t faastf1-api .

FROM python:3.13.18-slim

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
    python -m pip install -r requirements.txt && python -m pip uninstall -y nvidia-nccl-cu12  # half a gigabyte, only for training on GPUs

USER appuser

# Copy only what the API needs.
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser api/ ./api/
COPY --chown=appuser:appuser artifacts/ ./artifacts/

EXPOSE 8001

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8001"]
