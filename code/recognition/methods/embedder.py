import numpy as np
import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from umucv.util import check_and_download

name = "embedder"
extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.webp']

_MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_small/float32/1/mobilenet_v3_small.tflite"
_MODEL_FILE = "embedder.tflite"

check_and_download(_MODEL_FILE, _MODEL_URL)

_options = vision.ImageEmbedderOptions(
    base_options=python.BaseOptions(model_asset_path=_MODEL_FILE),
    l2_normalize=True,
    quantize=False
)
_embedder = vision.ImageEmbedder.create_from_options(_options)


def _get_embedding(img_bgr):
    rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _embedder.embed(mpimg)
    return np.array(result.embeddings[0].embedding, dtype=np.float32)


def precompute(img_bgr):
    emb = _get_embedding(img_bgr)
    return {'embedding': emb}


def compare(feat_query, feat_model):
    return float(feat_query['embedding'] @ feat_model['embedding'])


def precompute_query(img_bgr):
    return precompute(img_bgr)
