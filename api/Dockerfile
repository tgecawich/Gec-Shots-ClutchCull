FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Bake the ML models into the image so cold starts don't re-download them
# (YOLOX person detector ~35MB, YuNet face detector ~230KB).
RUN mkdir -p models && \
    curl -sL -o models/object_detection_yolox_2022nov.onnx \
      "https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx" && \
    curl -sL -o models/face_detection_yunet_2023mar.onnx \
      "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

# Jersey-number reader for the Player albums tool: the PP-OCRv6 small text
# finder (10MB) and text reader (21MB), Apache-2.0. They ship inside the
# rapidocr wheel on PyPI, so they are taken from that pinned wheel rather than
# from a second host, and checked against the hashes in its model registry.
# Only the two files are kept; the package itself is not installed.
RUN pip download --no-deps --no-cache-dir -d /tmp/rapidocr rapidocr==3.10.1 && \
    python -c "import glob, zipfile; z = zipfile.ZipFile(glob.glob('/tmp/rapidocr/*.whl')[0]); [open('models/' + n, 'wb').write(z.read('rapidocr/models/' + n)) for n in ('PP-OCRv6_det_small.onnx', 'PP-OCRv6_rec_small.onnx')]" && \
    echo "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f  models/PP-OCRv6_det_small.onnx" | sha256sum -c - && \
    echo "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884  models/PP-OCRv6_rec_small.onnx" | sha256sum -c - && \
    rm -rf /tmp/rapidocr

COPY . ./

# glibc gives every thread its own pool of memory and is slow to hand any of
# it back, which on a 512MB box is the difference between fitting and not.
# Two pools for the whole process instead of one per thread.
ENV MALLOC_ARENA_MAX=2

# Listens on $PORT (Render) with a 7860 fallback (Hugging Face).
EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
