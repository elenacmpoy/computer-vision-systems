#!/usr/bin/env python

import numpy as np
import cv2 as cv
import os
import sys
import glob
import time
import importlib
import argparse
import pickle

from umucv.stream import autoStream
from umucv.util  import putText

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--models', type=str, default='models',
                    help='Directory with model images')
parser.add_argument('--method', type=str, default='embedder',
                    help='Comparison method (module name in methods/)')
parser.add_argument('--top', type=int, default=5,
                    help='Number of top matches to show')
args, _ = parser.parse_known_args()

METHODS_DIR = os.path.join(os.path.dirname(__file__), 'methods')
sys.path.insert(0, os.path.dirname(__file__))


def discover_methods():
    available = {}
    for f in glob.glob(os.path.join(METHODS_DIR, '*.py')):
        modname = os.path.splitext(os.path.basename(f))[0]
        if modname.startswith('_'):
            continue
        try:
            mod = importlib.import_module(f'methods.{modname}')
            if hasattr(mod, 'precompute') and hasattr(mod, 'compare'):
                available[getattr(mod, 'name', modname)] = mod
        except Exception as e:
            print(f"[Warning] Could not load method '{modname}': {e}")
    return available


METHODS = discover_methods()
print(f"[Methods] Available: {list(METHODS.keys())}")

if args.method not in METHODS:
    print(f"[Error] Method '{args.method}' not found. Available: {list(METHODS.keys())}")
    sys.exit(1)

current_method_name = args.method
method = METHODS[current_method_name]
print(f"[Method] Using: {method.name}")


class ModelDB:
    def __init__(self, directory, method_module):
        self.directory = directory
        self.method = method_module
        self.models = []
        os.makedirs(directory, exist_ok=True)

    def load_from_directory(self):
        self.models.clear()
        exts = getattr(self.method, 'extensions', ['.png', '.jpg', '.jpeg', '.bmp'])
        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(self.directory, f'*{ext}')))
            files.extend(glob.glob(os.path.join(self.directory, f'*{ext.upper()}')))
        files = sorted(set(files))

        print(f"[Models] Loading {len(files)} images from '{self.directory}'...")
        for fpath in files:
            img = cv.imread(fpath)
            if img is None:
                print(f"  [Skip] Could not read {fpath}")
                continue
            name = os.path.splitext(os.path.basename(fpath))[0]
            self._add_model(name, img)
        print(f"[Models] Loaded {len(self.models)} models.")

    def _add_model(self, name, img):
        t0 = time.time()
        features = self.method.precompute(img)
        dt = time.time() - t0
        thumb = cv.resize(img, (80, 80))
        self.models.append({
            'name': name,
            'image': img,
            'features': features,
            'thumb': thumb
        })
        print(f"  [{name}] precomputed in {dt*1000:.0f}ms")

    def add_live(self, name, img):
        self._add_model(name, img)
        path = os.path.join(self.directory, f'{name}.png')
        cv.imwrite(path, img)
        print(f"[Models] Saved '{path}'")

    def remove(self, idx):
        if 0 <= idx < len(self.models):
            m = self.models.pop(idx)
            print(f"[Models] Removed '{m['name']}'")

    def recompute_all(self, new_method):
        self.method = new_method
        for m in self.models:
            m['features'] = new_method.precompute(m['image'])

    def compare_all(self, query_features):
        results = []
        for i, m in enumerate(self.models):
            score = self.method.compare(query_features, m['features'])
            results.append({
                'index': i,
                'name': m['name'],
                'score': score,
                'thumb': m['thumb']
            })
        results.sort(key=lambda r: r['score'], reverse=True)
        return results

    def save_features(self):
        path = os.path.join(self.directory, f'_features_{self.method.name}.pkl')
        data = {m['name']: m['features'] for m in self.models}
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"[Models] Features saved to '{path}'")


db = ModelDB(args.models, method)
db.load_from_directory()


def draw_results(frame, results, top_n):
    h, w = frame.shape[:2]

    panel_w = 200
    panel = np.zeros((h, panel_w, 3), dtype=np.uint8) + 30

    putText(panel, f"Method: {current_method_name}", (5, 16), color=(0, 255, 255))
    putText(panel, f"Models: {len(db.models)}", (5, 32), color=(200, 200, 200))

    y_offset = 55
    for rank, r in enumerate(results[:top_n]):
        thumb = r['thumb']
        th, tw = thumb.shape[:2]
        if y_offset + th + 20 > h:
            break

        panel[y_offset:y_offset+th, 5:5+tw] = thumb

        bar_x = 90
        bar_w = panel_w - bar_x - 10
        score = max(0, min(1, r['score']))
        bar_filled = int(score * bar_w)

        color = (0, int(255 * score), int(255 * (1 - score)))
        cv.rectangle(panel, (bar_x, y_offset + 5), (bar_x + bar_filled, y_offset + 20), color, -1)
        cv.rectangle(panel, (bar_x, y_offset + 5), (bar_x + bar_w, y_offset + 20), (100, 100, 100), 1)

        putText(panel, f"{rank+1}. {r['name']}", (bar_x, y_offset + 35), color=(255, 255, 255))
        putText(panel, f"   {r['score']:.3f}", (bar_x, y_offset + 50), color=(180, 180, 180))

        y_offset += th + 25

    if results:
        best = results[0]
        conf = best['score']
        label = best['name']
        c = (0, 255, 0) if conf > 0.5 else (0, 200, 255) if conf > 0.3 else (0, 0, 255)
        putText(frame, f"Best: {label} ({conf:.3f})", (5, 16), color=c)

    combined = np.hstack([frame, panel])
    return combined


win = "recognize"
cv.namedWindow(win, cv.WINDOW_AUTOSIZE)

method_names = list(METHODS.keys())

for key, frame in autoStream():

    if key == ord('c'):
        name = input("[Capture] Enter model name: ").strip()
        if name:
            db.add_live(name, frame.copy())
        else:
            print("[Capture] Cancelled (empty name)")

    elif key == ord('s'):
        db.save_features()

    elif key == ord('d') and db.models:
        db.remove(len(db.models) - 1)

    elif key == ord('m'):
        idx = method_names.index(current_method_name) if current_method_name in method_names else -1
        idx = (idx + 1) % len(method_names)
        current_method_name = method_names[idx]
        method = METHODS[current_method_name]
        print(f"[Method] Switched to: {method.name}")
        print("[Method] Recomputing model features...")
        db.recompute_all(method)

    if not db.models:
        putText(frame, "No models loaded. Press 'c' to capture.", (5, 16), color=(0, 0, 255))
        putText(frame, f"Models dir: {args.models}/", (5, 32), color=(200, 200, 200))
        cv.imshow(win, frame)
        continue

    t0 = time.time()
    query_feat = method.precompute_query(frame)
    results = db.compare_all(query_feat)
    dt = time.time() - t0

    putText(frame, f"{dt*1000:.0f}ms", (frame.shape[1] - 70, 16), color=(200, 200, 200))
    combined = draw_results(frame, results, args.top)
    cv.imshow(win, combined)

cv.destroyAllWindows()
