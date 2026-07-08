import numpy as np
import cv2 as cv

name = "sift"
extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.webp']

_sift    = cv.SIFT_create(nfeatures=500)
_matcher = cv.BFMatcher()

_RATIO = 0.75


def precompute(img_bgr):
    gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
    kps, des = _sift.detectAndCompute(gray, mask=None)
    pts    = np.array([kp.pt    for kp in kps], dtype=np.float32) if kps else np.zeros((0, 2), dtype=np.float32)
    sizes  = np.array([kp.size  for kp in kps], dtype=np.float32) if kps else np.zeros(0, dtype=np.float32)
    angles = np.array([kp.angle for kp in kps], dtype=np.float32) if kps else np.zeros(0, dtype=np.float32)
    return {
        'descriptors': des,
        'points': pts,
        'sizes': sizes,
        'angles': angles,
        'n_keypoints': len(kps),
        'shape': img_bgr.shape[:2]
    }


def precompute_query(img_bgr):
    return precompute(img_bgr)


def compare(feat_query, feat_model):
    dq = feat_query['descriptors']
    dm = feat_model['descriptors']

    if dq is None or dm is None or len(dq) < 2 or len(dm) < 2:
        return 0.0

    matches = _matcher.knnMatch(dq, dm, k=2)

    good = 0
    for m in matches:
        if len(m) >= 2:
            best, second = m
            if best.distance < _RATIO * second.distance:
                good += 1

    denom = min(feat_query['n_keypoints'], feat_model['n_keypoints'])
    return good / max(denom, 1)
