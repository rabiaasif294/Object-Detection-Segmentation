
FROM mvtec-bottle-anomaly:latest

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV STREAMLIT_SERVER_HEADLESS=true

RUN pip install --no-cache-dir --timeout 300 --retries 5 \
    PyYAML tqdm psutil py-cpuinfo opencv-python-headless ultralytics-thop

RUN pip install --no-cache-dir --timeout 300 --retries 5 --no-deps ultralytics==8.4.239

COPY app.py .
COPY models/ ./models/

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
