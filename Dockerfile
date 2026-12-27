# syntax=docker/dockerfile:1

FROM python:3.13.18-slim

# FastF1 and Streamlit look for a home folder; appuser has none.
ENV HOME=/tmp

# Prevents Python from writing pyc files.
ENV PYTHONDONTWRITEBYTECODE=1

# Keeps Python from buffering stdout and stderr to avoid situations where
# the application crashes without emitting any logs due to buffering.
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Create a non-privileged user that the app will run under.
# See https://docs.docker.com/go/dockerfile-user-best-practices/
ARG UID=10001
RUN adduser \
    --disabled-password \
    --gecos "" \
    --home "/nonexistent" \
    --shell "/sbin/nologin" \
    --no-create-home \
    --uid "${UID}" \
    appuser

# Download dependencies as a separate step to take advantage of Docker's caching.
# Leverage a cache mount to /root/.cache/pip to speed up subsequent builds.
# Leverage a bind mount to requirements.txt to avoid having to copy them into
# into this layer.
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=requirements.txt,target=requirements.txt \
    python -m pip install -r requirements.txt && python -m pip uninstall -y nvidia-nccl-cu12  # half a gigabyte, only for training on GPUs

# Copy the source code and give the app a cache folder it may write to.
# Without this the first race download failed on a read-only /app/data.
COPY --chown=appuser:appuser . .
RUN mkdir -p /app/data && chown appuser:appuser /app/data

# Switch to the non-privileged user to run the application.
USER appuser

# Expose the port that the application listens on.
EXPOSE 8000

# Run the application.
# Pin Streamlit to the exposed port and bind all interfaces (required inside a
# container). NOTE: the app has NO built-in authentication — do not publish this
# port to an untrusted network. Put an authenticating reverse proxy in front,
# or keep the published port bound to localhost on the host (e.g. compose
# "127.0.0.1:8000:8000"). XSRF protection is left at Streamlit's secure default.
CMD ["streamlit", "run", "src/app/dashboard/main.py", \
     "--server.port=8000", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
