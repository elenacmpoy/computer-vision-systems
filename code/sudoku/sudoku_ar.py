#!/usr/bin/env python3
import numpy as np
import cv2 as cv
from umucv.stream import autoStream
from umucv.util   import putText


_solve_count = [0]
_SOLVE_MAX   = 300000


def is_valid_board(b):
    for r in range(9):
        row = b[r]; nums = row[row > 0]
        if len(nums) != len(set(nums.tolist())):
            return False
    for c in range(9):
        col = b[:, c]; nums = col[col > 0]
        if len(nums) != len(set(nums.tolist())):
            return False
    for br in range(3):
        for bc in range(3):
            blk = b[br * 3:br * 3 + 3, bc * 3:bc * 3 + 3].flatten()
            nums = blk[blk > 0]
            if len(nums) != len(set(nums.tolist())):
                return False
    return True


def solve(b):
    if _solve_count[0] > _SOLVE_MAX:
        return False
    _solve_count[0] += 1
    for r in range(9):
        for c in range(9):
            if b[r, c] == 0:
                row = b[r]
                col = b[:, c]
                box = b[r // 3 * 3:r // 3 * 3 + 3, c // 3 * 3:c // 3 * 3 + 3]
                for n in range(1, 10):
                    if n in row or n in col or n in box:
                        continue
                    b[r, c] = n
                    if solve(b):
                        return True
                    b[r, c] = 0
                return False
    return True


def _order_corners(quad):
    pts = quad.reshape(4, 2).astype(np.float32)
    cx, cy = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    pts = pts[np.argsort(angles)]
    s = pts.sum(axis=1)
    pts = np.roll(pts, -int(np.argmin(s)), axis=0)
    return pts.astype(np.float32)


def _quad_min_side(approx):
    pts = approx.reshape(4, 2)
    return float(min(np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)))


def _approx_quad(c):
    peri = cv.arcLength(c, True)
    best = None
    best_min = 0.0
    for eps in (0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06):
        approx = cv.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4 and cv.isContourConvex(approx):
            ms = _quad_min_side(approx)
            if ms > best_min:
                best_min = ms
                best = approx
    if best is not None and best_min > 10:
        return best

    hull = cv.convexHull(c)
    peri_h = cv.arcLength(hull, True)
    best = None
    best_min = 0.0
    for eps in (0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05):
        approx = cv.approxPolyDP(hull, eps * peri_h, True)
        if len(approx) == 4 and cv.isContourConvex(approx):
            ms = _quad_min_side(approx)
            if ms > best_min:
                best_min = ms
                best = approx
    if best is not None and best_min > 10:
        return best
    return None


def find_grid(frame, min_area_frac=0.015, return_mask=False, verbose=False):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    h_img, w_img = gray.shape

    blk = max(11, ((min(h_img, w_img) // 30) | 1))
    bin_ = cv.adaptiveThreshold(blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv.THRESH_BINARY_INV, blk, 5)

    med  = float(np.median(blur))
    low  = int(max(0,   0.66 * med))
    high = int(min(255, 1.33 * med))
    edges = cv.Canny(blur, low, high)

    mask = cv.bitwise_or(bin_, edges)
    k = max(3, ((min(h_img, w_img) // 200) | 1))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((k, k), np.uint8))

    cs, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    if verbose:
        print(f"\n[DEBUG] {len(cs)} contornos, imagen {w_img}x{h_img}")
    if not cs:
        return (None, mask) if return_mask else None

    H, W = frame.shape[:2]
    min_area = min_area_frac * H * W
    max_area = 0.95 * H * W

    cs = sorted(cs, key=cv.contourArea, reverse=True)

    candidates = []
    for i, c in enumerate(cs[:30]):
        area = cv.contourArea(c)
        if area < min_area:
            if verbose: print(f"  #{i} area={int(area)} < min={int(min_area)} -> STOP")
            break
        if area > max_area:
            if verbose: print(f"  #{i} area={int(area)} too big -> skip")
            continue

        quad = _approx_quad(c)
        if quad is None:
            if verbose: print(f"  #{i} area={int(area)} no_quad -> skip")
            continue

        ordered = _order_corners(quad)
        tl, tr, br, bl = ordered

        sides = np.array([np.linalg.norm(tr - tl),
                          np.linalg.norm(br - tr),
                          np.linalg.norm(bl - br),
                          np.linalg.norm(tl - bl)])
        if sides.min() < 30:
            if verbose: print(f"  #{i} side_min={sides.min():.0f} < 30 -> skip")
            continue

        avg_w = (sides[0] + sides[2]) / 2
        avg_h = (sides[1] + sides[3]) / 2
        aspect = avg_w / max(avg_h, 1)
        if not (0.6 <= aspect <= 1.7):
            if verbose: print(f"  #{i} aspect={aspect:.2f} out of [0.6,1.7] -> skip")
            continue

        canvas = np.zeros_like(mask)
        cv.fillConvexPoly(canvas, ordered.astype(np.int32), 255)
        n_total  = int(cv.countNonZero(canvas))
        if n_total < 100:
            continue
        n_inside = int(cv.countNonZero(cv.bitwise_and(mask, canvas)))
        dark_frac = n_inside / n_total
        if dark_frac < 0.05:
            if verbose: print(f"  #{i} aspect={aspect:.2f} dark={dark_frac:.2f} < 0.05 -> skip")
            continue

        aspect_score = 1.0 / (1.0 + abs(aspect - 1.0))
        area_score   = area / (H * W)
        score        = aspect_score * (0.5 + dark_frac) * (1.0 + 0.3 * area_score)

        if verbose:
            print(f"  #{i} OK  area={int(area)}  aspect={aspect:.2f}  "
                  f"dark={dark_frac:.2f}  score={score:.3f}")

        candidates.append((score, ordered))

    if not candidates:
        return (None, mask) if return_mask else None

    candidates.sort(key=lambda x: -x[0])
    best = candidates[0][1]
    return (best, mask) if return_mask else best


TPL_SIZE = 40

HERSHEY_FONTS = [
    (cv.FONT_HERSHEY_SIMPLEX, [2, 3, 4, 5]),
    (cv.FONT_HERSHEY_DUPLEX,  [2, 3, 4]),
    (cv.FONT_HERSHEY_TRIPLEX, [2, 3, 4]),
    (cv.FONT_HERSHEY_COMPLEX, [2, 3, 4]),
    (cv.FONT_HERSHEY_PLAIN,   [3, 5, 7]),
]

def make_templates():
    tpls = {d: [] for d in range(1, 10)}
    for font, thicks in HERSHEY_FONTS:
        for thick in thicks:
            for d in range(1, 10):
                canvas = np.zeros((140, 140), dtype=np.uint8)
                cv.putText(canvas, str(d), (25, 110), font, 3.0, 255, thick)
                ys, xs = np.where(canvas > 0)
                if len(ys) == 0:
                    continue
                crop = canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                tpls[d].append(cv.resize(crop, (TPL_SIZE, TPL_SIZE)))
    return tpls

TEMPLATES = make_templates()
print(f"Templates: {sum(len(v) for v in TEMPLATES.values())} variantes para {len(TEMPLATES)} digitos")


_CONF_THR = 0.32


def _classify_core(cell_gray):
    h, w = cell_gray.shape
    m    = h // 8
    central = cell_gray[m:h - m, m:w - m]
    ch, cw = central.shape
    cell_area = ch * cw

    if float(central.std()) < 12.0:
        return 0, 0.0

    _, bin_ = cv.threshold(central, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    if (bin_ > 0).mean() < 0.035:
        return 0, 0.0

    n, labels, stats, _ = cv.connectedComponentsWithStats(bin_, connectivity=8)
    if n <= 1:
        return 0, 0.0
    sizes = stats[1:, cv.CC_STAT_AREA]
    if sizes.size == 0 or sizes.max() < cell_area * 0.02:
        return 0, 0.0

    idx = 1 + int(np.argmax(sizes))
    x, y, w_, h_, _ = stats[idx]

    if w_ < 4 or h_ < 8:
        return 0, 0.0

    touches = int(x <= 0) + int(y <= 0) + int(x + w_ >= cw) + int(y + h_ >= ch)
    if touches >= 2:
        return 0, 0.0

    aspect = w_ / max(h_, 1)
    if not (0.10 <= aspect <= 1.3):
        return 0, 0.0

    digit = (labels[y:y + h_, x:x + w_] == idx).astype(np.uint8) * 255
    target = TPL_SIZE
    scale  = min(target / max(w_, 1), target / max(h_, 1))
    nw, nh = max(1, int(w_ * scale)), max(1, int(h_ * scale))
    resized = cv.resize(digit, (nw, nh))
    canvas  = np.zeros((target, target), dtype=np.uint8)
    canvas[(target - nh) // 2:(target - nh) // 2 + nh,
           (target - nw) // 2:(target - nw) // 2 + nw] = resized

    a = canvas.astype(np.float32).flatten()
    a = (a - a.mean()) / (a.std() + 1e-6)

    best_d, best_score = 0, -10.0
    for d, tpl_list in TEMPLATES.items():
        for tpl in tpl_list:
            b = tpl.astype(np.float32).flatten()
            b = (b - b.mean()) / (b.std() + 1e-6)
            score = float(np.dot(a, b) / a.size)
            if score > best_score:
                best_score, best_d = score, d

    if best_score < _CONF_THR:
        return 0, 0.0

    if best_d in (6, 8):
        closed = cv.morphologyEx(canvas, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        inv = (closed == 0).astype(np.uint8)
        n_, _, st_, _ = cv.connectedComponentsWithStats(inv, connectivity=8)
        ch_, cw_ = closed.shape
        holes = 0
        for i in range(1, n_):
            x_, y_, w__, h__, a_ = st_[i]
            if x_ > 0 and y_ > 0 and x_ + w__ < cw_ and y_ + h__ < ch_ and a_ > 5:
                holes += 1
        if holes >= 2:
            best_d = 8
        elif holes == 1:
            best_d = 6

    if best_d in (2, 7):
        ys_, _ = np.where(canvas > 0)
        if len(ys_) > 0:
            cy_ratio = float(ys_.mean()) / canvas.shape[0]
            if best_d == 7 and cy_ratio > 0.48:
                best_d = 2
            elif best_d == 2 and cy_ratio < 0.42:
                best_d = 7

    if best_d in (1, 4):
        if aspect < 0.45:
            best_d = 1
        elif aspect > 0.55:
            best_d = 4

    return best_d, best_score


def classify_cell(cell_gray):
    return _classify_core(cell_gray)[0]


def classify_cell_full(cell_gray):
    return _classify_core(cell_gray)


def read_board(rect_bgr):
    rect_gray = cv.cvtColor(rect_bgr, cv.COLOR_BGR2GRAY)
    board = np.zeros((9, 9), dtype=int)
    total = 0.0
    for r in range(9):
        for c in range(9):
            cell = rect_gray[r * CELL:(r + 1) * CELL,
                             c * CELL:(c + 1) * CELL]
            d, s = classify_cell_full(cell)
            board[r, c] = d
            if d > 0:
                total += s
    return board, total


WIN = "Sudoku AR"
cv.namedWindow(WIN)

SIZE = 720
CELL = SIZE // 9

solved_board  = None
initial_board = None

print("Pulsa 'r' leer/resolver | 'm' rectificada | 'c' limpiar | 'd' mask | 'p' diag | 'q' salir")

stream         = autoStream()
last_frame     = None
stream_done    = False
show_debug     = False
show_rect      = False
rot_offset     = 0

while True:
    if not stream_done:
        try:
            key, frame = next(stream)
            last_frame = frame.copy()
        except StopIteration:
            stream_done = True
            if last_frame is None:
                break
            key   = cv.waitKey(20) & 0xFF
            frame = last_frame.copy()
    else:
        key   = cv.waitKey(20) & 0xFF
        frame = last_frame.copy()

    verbose_this = (key == ord('p'))
    corners, mask = find_grid(frame, return_mask=True, verbose=verbose_this)

    if key == ord('d'):
        show_debug = not show_debug

    if show_debug:
        dbg_h = 400
        dbg_w = int(mask.shape[1] * dbg_h / mask.shape[0])
        cv.imshow("debug mask", cv.resize(mask, (dbg_w, dbg_h)))

    if key == ord('m'):
        show_rect = not show_rect

    if corners is not None:
        corners_rot = np.roll(corners, -rot_offset, axis=0)
        cv.polylines(frame, [corners_rot.astype(np.int32)], True, (0, 220, 0), 2)

        dst   = np.array([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]], dtype=np.float32)
        Hmat  = cv.getPerspectiveTransform(corners_rot, dst)
        H_inv = np.linalg.inv(Hmat)

        cx_q, cy_q = corners_rot.mean(axis=0)
        inset_rot  = corners_rot + (np.array([cx_q, cy_q], dtype=np.float32) - corners_rot) * 0.025

        if show_rect:
            Hp = cv.getPerspectiveTransform(inset_rot.astype(np.float32), dst)
            cv.imshow("rectificada (preview)", cv.warpPerspective(frame, Hp, (SIZE, SIZE)))

        if key == ord('r'):
            best_score = -1.0
            best_off   = 0
            best_rect  = None
            best_board = None
            scores_per_rot = []
            for trial in range(4):
                tc = np.roll(corners, -trial, axis=0)
                cxt, cyt = tc.mean(axis=0)
                inset_t = tc + (np.array([cxt, cyt], dtype=np.float32) - tc) * 0.025
                Ht = cv.getPerspectiveTransform(inset_t.astype(np.float32), dst)
                rect_t = cv.warpPerspective(frame, Ht, (SIZE, SIZE))
                b_t, s_t = read_board(rect_t)
                scores_per_rot.append((trial, int((b_t > 0).sum()), s_t))
                if s_t > best_score:
                    best_score = s_t
                    best_off   = trial
                    best_rect  = rect_t
                    best_board = b_t

            rot_offset = best_off
            corners_rot = np.roll(corners, -rot_offset, axis=0)
            Hmat   = cv.getPerspectiveTransform(corners_rot, dst)
            H_inv  = np.linalg.inv(Hmat)
            rect   = best_rect
            board  = best_board

            print(f"Orientacion: offset={best_off} ({best_off*90}°)  scores={scores_per_rot}")
            print("Tablero leido:")
            for row in board:
                print(" ".join(str(x) if x else '.' for x in row))

            initial_board = board.copy()
            if not is_valid_board(board):
                solved_board = None
                print("Tablero INVALIDO (algun digito repetido en fila/columna/bloque).")
                print("El OCR ha leido mal. Prueba con otra postura o mejor iluminacion.")
            else:
                _solve_count[0] = 0
                if solve(board):
                    solved_board = board
                    print(f"Resuelto en {_solve_count[0]} pasos.")
                else:
                    solved_board = None
                    if _solve_count[0] >= _SOLVE_MAX:
                        print(f"Solver abortado tras {_SOLVE_MAX} pasos.")
                    else:
                        print("Sin solucion con esta lectura.")

            cv.imshow("rectificada", rect)

        elif key == ord('c'):
            solved_board  = None
            initial_board = None

        if solved_board is not None and initial_board is not None:
            for r in range(9):
                for c in range(9):
                    if initial_board[r, c] != 0:
                        continue
                    u  = c * CELL + CELL // 2
                    v  = r * CELL + CELL // 2
                    pt = cv.perspectiveTransform(
                        np.array([[[u, v]]], dtype=np.float32), H_inv)[0][0]
                    x, y = int(pt[0]), int(pt[1])
                    text = str(solved_board[r, c])
                    (tw, th), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    cv.putText(frame, text, (x - tw // 2, y + th // 2),
                               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2, cv.LINE_AA)

        status = "[sudoku detectado]"
        if solved_board is not None:
            status += "  [RESUELTO]"
        putText(frame, status, (10, 22), color=(0, 220, 0))
    else:
        putText(frame, "buscando sudoku...", (10, 22), color=(0, 180, 255))

    putText(frame, "r=leer/resolver  c=limpiar  q=salir",
            (10, frame.shape[0] - 10), color=(180, 180, 180))

    cv.imshow(WIN, frame)
    if key in (ord('q'), 27):
        break

cv.destroyAllWindows()
