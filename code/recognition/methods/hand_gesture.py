import numpy as np
import cv2 as cv
import mediapipe as mp

name = "hand_gesture"
extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.webp']

_mp_hands = mp.solutions.hands
_hands = _mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]


def _extract_landmarks(img_bgr):
    rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)
    results = _hands.process(rgb)

    if not results.multi_hand_landmarks:
        return None

    lm = results.multi_hand_landmarks[0]
    pts = np.array([[lm.landmark[k].x, lm.landmark[k].y] for k in range(21)],
                   dtype=np.float64)
    return pts


def _normalise(pts):
    pts = pts - pts.mean(axis=0)
    s = np.linalg.norm(pts)
    if s > 1e-8:
        pts = pts / s
    return pts


def _procrustes_distance(P, Q):
    M = P.T @ Q
    U, S, Vt = np.linalg.svd(M)
    d = np.linalg.det(U @ Vt)
    D = np.diag([1.0, np.sign(d)])
    R = (U @ D @ Vt).T

    Q_aligned = Q @ R
    dist = np.linalg.norm(P - Q_aligned)
    return dist


def precompute(img_bgr):
    raw = _extract_landmarks(img_bgr)
    if raw is None:
        return {'landmarks': None}
    norm = _normalise(raw)
    return {'landmarks': norm, 'raw': raw}


def precompute_query(img_bgr):
    return precompute(img_bgr)


def compare(feat_query, feat_model):
    lq = feat_query.get('landmarks')
    lm = feat_model.get('landmarks')

    if lq is None or lm is None:
        return 0.0

    dist = _procrustes_distance(lq, lm)
    similarity = max(0.0, 1.0 - dist)
    return similarity
