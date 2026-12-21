# The hourly price logger for a Cloud Run job (fpl_model/prices/log_prices.py). Built by tools/deploy_price_logger.py
# from a staging folder holding only fpl_model/paths.py and fpl_model/prices/; no data goes up.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

WORKDIR /app
RUN pip install --no-cache-dir requests==2.32.5
COPY fpl_model/ fpl_model/

# The Cloud Storage bucket is mounted at /mnt/prices by the job (--add-volume).
CMD ["python", "-u", "-X", "utf8", "-m", "fpl_model.prices.log_prices", "--out", "/mnt/prices"]
