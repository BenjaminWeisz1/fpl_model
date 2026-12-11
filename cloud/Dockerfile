# The Solver service for Google Cloud Run (fpl_model/optimizer/cloud_service.py). Built by tools/deploy_solver.py from
# a staging folder holding only the fpl_model package, requirements.txt and the week's three projection files.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    # Cloud Run ends a request at 60 minutes: stop a run before that (Deep's solver itself stops at 30)
    SOLVER_RUN_LIMIT_S=3480 \
    # Cloud Run can report the host's core count; the service has 2 vCPU
    SOLVER_THREADS=2

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY fpl_model/ fpl_model/
COPY data/ data/

RUN useradd --no-create-home --shell /usr/sbin/nologin solver
USER solver

CMD ["python", "-u", "-X", "utf8", "-m", "fpl_model.optimizer.cloud_service"]
