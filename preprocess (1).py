import os
from pathlib import Path
import cv2
import numpy as np
PAD = 520
SEARCH_SCALE = 0.45


# ---------- utils ----------



def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def imread_rgb(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def imwrite_rgb(path: Path, img_rgb: np.ndarray):
    ensure_dir(path.parent)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])

# ---------- photometric normalization ----------

def gray_world_white_balance(img_rgb: np.ndarray) -> np.ndarray:
    img = img_rgb.astype(np.float32) + 1e-6
    mean = img.reshape(-1, 3).mean(axis=0)
    scale = mean.mean() / mean
    balanced = np.clip(img * scale, 0, 255).astype(np.uint8)
    return balanced

def clahe_luminance(img_rgb: np.ndarray, clip=2.0, tile=(8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)

def gamma_correct(img_rgb: np.ndarray, gamma=0.95) -> np.ndarray:
    if abs(gamma - 1.0) < 1e-3:
        return img_rgb
    inv = 1.0 / gamma
    lut = (np.linspace(0, 1, 256) ** inv * 255).astype(np.uint8)
    return cv2.LUT(img_rgb, lut)

def denoise_bilateral(img_rgb: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(img_rgb, d=5, sigmaColor=25, sigmaSpace=25)

def estimate_tilt_deg_vlines(img_rgb, canny1=40, canny2=120, hough_thr=80, min_len_ratio=0.18):
    """
    Hrubý odhad malého natočení (deg) podle svislých čar mřížky.
    Hledá téměř svislé úsečky a vrátí medián odchylky od 90°.
    """
    import math
    h, w = img_rgb.shape[:2]
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (3,3), 0)
    edges = cv2.Canny(g, canny1, canny2)

    min_len = int(min(h, w) * min_len_ratio)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/1800, threshold=hough_thr,
                            minLineLength=min_len, maxLineGap=6)
    if lines is None:
        return 0.0
    angs = []
    for x1,y1,x2,y2 in lines[:,0,:]:
        dx, dy = x2-x1, y2-y1
        if abs(dx) < 1 and abs(dy) < 1:
            continue
        ang = math.degrees(math.atan2(-dy, dx))  # 0° = vodorovně
        # chceme jen téměř svislé: kolem 90° nebo -90°
        if abs(abs(ang) - 90.0) <= 8.0:
            # převeď na odchylku od přesně svislé
            dev = (90.0 - abs(ang))
            # zachovej znaménko podle orientace (kladné = po směru hod. ručiček)
            dev = dev if ang > 0 else -dev
            angs.append(dev)
    if not angs:
        return 0.0
    # robustní medián + ořez outlierů
    med = float(np.median(angs))
    return med

def deskew_small_angle(img_rgb, limit_deg=3.0):
    """Vrátí (img_rot, angle_deg). Rotuje bíle vyplněným okrajem, pokud |angle|<=limit."""
    ang = estimate_tilt_deg_vlines(img_rgb)
    if abs(ang) < 0.15 or abs(ang) > limit_deg:
        return img_rgb, 0.0
    h, w = img_rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w/2.0, h/2.0), ang, 1.0)
    rot = cv2.warpAffine(img_rgb, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
    return rot, ang



# ---------- geometric alignment ----------
def try_rotations(img_rgb):
    """Vrátí nejlepší rotaci 0/90/180/270 podle počtu ORB shod s template."""
    def rot90(x): return np.rot90(x, k=1)
    def rot180(x): return np.rot90(x, k=2)
    def rot270(x): return np.rot90(x, k=3)
    return {
        0: (lambda x: x),
        90: rot90,
        180: rot180,
        270: rot270
    }

def warp_with_padding(src_rgb, H, out_size, pad=PAD):
    """Warp na plátno větší než ref (pad ze všech stran), bílý okraj – nic se neodřízne."""
    w, h = out_size
    W, Hh = w + 2*pad, h + 2*pad
    # posuneme homografii, protože výsledný canvas začíná o 'pad' vlevo/nahoře
    T = np.array([[1, 0, pad],
                  [0, 1, pad],
                  [0, 0,   1]], dtype=np.float32)
    H_pad = T @ H
    warped = cv2.warpPerspective(
        src_rgb, H_pad, (W, Hh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
    )
    return warped

def safe_crop(img, x0, y0, ref_w, ref_h):
    H, W = img.shape[:2]
    canvas = np.full((ref_h, ref_w, 3), 255, np.uint8)
    xs = max(0, min(W - ref_w, x0))
    ys = max(0, min(H - ref_h, y0))
    sub = img[ys:ys+ref_h, xs:xs+ref_w]
    canvas[:sub.shape[0], :sub.shape[1]] = sub
    return canvas

def refine_translation_templ(aligned_rgb, ref_rgb, pad=220, search_scale=0.25):
    """
    Najde přesný posun pomocí matchTemplate, ale jen v okolí očekávané pozice
    (okno ~ search_scale * velikost šablony kolem bodu [pad,pad]).
    Díky tomu nehrozí záměna za vedlejší proužek.
    """
    ref_h, ref_w = ref_rgb.shape[:2]
    H, W = aligned_rgb.shape[:2]

    # velikost okna pro hledání (typicky 20–30 % rozměru šablony stačí)
    win_w = int(ref_w * search_scale)
    win_h = int(ref_h * search_scale)

    # souřadnice vyhledávacího okna v aligned_rgb
    x1 = max(0, pad - win_w)
    y1 = max(0, pad - win_h)
    x2 = min(W, pad + ref_w + win_w)
    y2 = min(H, pad + ref_h + win_h)

    roi = aligned_rgb[y1:y2, x1:x2]
    if roi.shape[0] < ref_h or roi.shape[1] < ref_w:
        # v krajním případě se vrať na full-rozsah (nemělo by nastat)
        roi = aligned_rgb
        x1, y1 = 0, 0

    a_gray = cv2.cvtColor(roi,     cv2.COLOR_RGB2GRAY)
    r_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    a_gray = cv2.GaussianBlur(a_gray, (5, 5), 0)
    r_gray = cv2.GaussianBlur(r_gray, (5, 5), 0)

    res = cv2.matchTemplate(a_gray, r_gray, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    x0_local, y0_local = max_loc

    # přepočet na souřadnice v aligned_rgb
    x0 = x1 + x0_local
    y0 = y1 + y0_local

    # bezpečný výřez přes helper (nikdy „nesežere“ okrajový proužek)

    return safe_crop(aligned_rgb, x0, y0, ref_w, ref_h)

def _proj_x(img):
    g = cv2.Sobel(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_32F, 1, 0, ksize=3)
    g = cv2.GaussianBlur(np.abs(g), (1, 31), 0)
    return g.sum(axis=0)

def estimate_strip_period(ref_rgb, min_w=120, max_w=380):
    """Autokorelace projekce v X → dominantní perioda (šířka proužku)."""
    px = _proj_x(ref_rgb).astype(np.float32)
    px = (px - px.mean()) / (px.std() + 1e-6)
    N = len(px)
    best_p, best_r = None, -1.0
    for p in range(min_w, min(max_w, N//2)):
        a = px[:-p]; b = px[p:]
        r = float(np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-6))
        if r > best_r:
            best_r, best_p = r, p
    return best_p or 0




def refine_translation_anchor_dual(aligned_rgb, ref_rgb, pad=PAD,
                                  anchor_left=(0.00, 0.10, 0.22, 0.86),
                                  anchor_mid =(0.38, 0.10, 0.58, 0.86),
                                  margin_xy=320, min_corr=0.60, period_snap=True):
    ref_h, ref_w = ref_rgb.shape[:2]
    H, W = aligned_rgb.shape[:2]

    def _find(anchor_box):
        ax0 = int(anchor_box[0]*ref_w); ay0 = int(anchor_box[1]*ref_h)
        ax1 = int(anchor_box[2]*ref_w); ay1 = int(anchor_box[3]*ref_h)
        tpl = ref_rgb[ay0:ay1, ax0:ax1]
        if tpl.size == 0:
            return None
        exp_x = pad + ax0; exp_y = pad + ay0
        x1 = max(0, exp_x - margin_xy); y1 = max(0, exp_y - margin_xy)
        x2 = min(W, exp_x + (ax1-ax0) + margin_xy); y2 = min(H, exp_y + (ay1-ay0) + margin_xy)
        roi = aligned_rgb[y1:y2, x1:x2]
        if roi.shape[0] < (ay1-ay0) or roi.shape[1] < (ax1-ax0):
            return None
        tg = cv2.GaussianBlur(cv2.cvtColor(tpl, cv2.COLOR_RGB2GRAY), (3,3), 0)
        rg = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY), (3,3), 0)
        res = cv2.matchTemplate(rg, tg, cv2.TM_CCOEFF_NORMED)
        _, vmax, _, vmax_loc = cv2.minMaxLoc(res)
        if vmax < min_corr:
            return None
        xa = x1 + vmax_loc[0]; ya = y1 + vmax_loc[1]
        return (xa, ya, ax0, ay0, vmax)

    mL = _find(anchor_left)
    mM = _find(anchor_mid)

    if mL is None and mM is None:
        return aligned_rgb  # žádná spolehlivá kotva

    # primárně se řiď levou kotvou, středová je kontrolní
    xa, ya, ax0, ay0, _ = mL if mL is not None else mM
    x0 = int(round(xa - ax0)); y0 = int(round(ya - ay0))

    # volitelně přicvakni x0 k násobku periody (odvozené od template)
    if period_snap:
        P = estimate_strip_period(ref_rgb)  # ~šířka proužku
        if P > 0:
            exp_x0 = pad  # očekávaný levý okraj šablony na canvase
            k = round((x0 - exp_x0) / float(P))
            x0 = int(round(exp_x0 + k * P))

    # clamp do platných mezí
    x0 = max(min(x0, W - ref_w), 0)
    y0 = max(min(y0, H - ref_h), 0)

    crop = safe_crop(aligned_rgb, x0, y0, ref_w, ref_h)

    # sanity-check: musí být něco vidět (ne bílá plachta)
    nonwhite = 1.0 - (np.mean((cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) > 250).astype(np.float32)))
    if nonwhite < 0.02:
        return aligned_rgb
    return crop

def _ncc(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    a -= a.mean(); b -= b.mean()
    den = (a.std() + 1e-6) * (b.std() + 1e-6)
    return float((a*b).sum() / den)

def choose_best_periodic_shift(aligned_rgb, ref_rgb, x0, y0, period, k_candidates=(-2, -1, 0, 1, 2), min_gain=0.07):
    """
    Vybere x0 + k*period podle korelace neperiodické levé kotvy.
    Přeskočí jen když zlepšení > min_gain (např. 0.04); jinak ponechá k=0.
    """
    ref_h, ref_w = ref_rgb.shape[:2]
    H, W = aligned_rgb.shape[:2]

    # neperiodická levá kotva (HODINA sloupec)
    ax0 = int(0.00 * ref_w); ax1 = int(0.20 * ref_w)
    ay0 = int(0.12 * ref_h); ay1 = int(0.84 * ref_h)
    ref_roi = cv2.cvtColor(ref_rgb[ay0:ay1, ax0:ax1], cv2.COLOR_RGB2GRAY)

    def _score_at(xx):
        xx = max(min(xx, W - ref_w), 0)
        cand = aligned_rgb[y0:y0+ref_h, xx:xx+ref_w]
        if cand.shape[0] != ref_h or cand.shape[1] != ref_w:
            return -1.0
        cand_roi = cv2.cvtColor(cand[ay0:ay1, ax0:ax1], cv2.COLOR_RGB2GRAY)
        return _ncc(cand_roi, ref_roi)

    base_score = _score_at(x0)
    best_k, best_score = 0, base_score
    for k in k_candidates:
        if k == 0:
            continue
        s = _score_at(int(round(x0 + k*period)))
        if s > best_score:
            best_k, best_score = k, s

    # povol přehození jen pokud je zlepšení dostatečné
    if best_score - base_score >= min_gain:
        x0 = int(round(x0 + best_k * period))

    x0 = max(min(x0, W - ref_w), 0)
    return x0, y0

def final_guard_fix(aligned_rgb, ref_rgb, min_gain=0.06):
    """
    Finální pojistka proti sežrání krajního proužku.
    Zhodnotí kandidáty posunu x o {-1,0,+1} periody podle součtu
    NCC dvou neperiodických oblastí: levý sloupec 'HODINA' a
    pravý okraj (šedý pruh s texty dole).
    """
    P = estimate_strip_period(ref_rgb)
    if not P or P <= 0:
        return aligned_rgb

    ref_h, ref_w = ref_rgb.shape[:2]

    # --- dvě neperiodické kotvy v REF ---
    # levá: HODINA
    lx0, lx1 = int(0.00*ref_w), int(0.20*ref_w)
    ly0, ly1 = int(0.12*ref_h), int(0.86*ref_h)
    ref_left = cv2.cvtColor(ref_rgb[ly0:ly1, lx0:lx1], cv2.COLOR_RGB2GRAY)

    # pravý okraj: širší pás vpravo + spodní textová oblast (neperiodická)
    rx0, rx1 = int(0.80*ref_w), int(0.99*ref_w)
    ry0, ry1 = int(0.08*ref_h), int(0.96*ref_h)
    ref_right = cv2.cvtColor(ref_rgb[ry0:ry1, rx0:rx1], cv2.COLOR_RGB2GRAY)

    def _score(img):
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        left  = g[ly0:ly1, lx0:lx1]
        right = g[ry0:ry1, rx0:rx1]
        # chráníme se proti out-of-bounds / špatné velikosti
        if left.shape != ref_left.shape or right.shape != ref_right.shape:
            return -1.0
        return _ncc(left, ref_left) + _ncc(right, ref_right)

    # vytvoř plátno na test posunů ±P
    canvas = np.full((ref_h, ref_w + 2*P, 3), 255, np.uint8)
    canvas[:, P:P+ref_w] = aligned_rgb

    # skóre pro k = {-1,0,+1}
    c0 = canvas[:, P:P+ref_w]
    cL = canvas[:, 0:ref_w]
    cR = canvas[:, 2*P:2*P+ref_w]
    s0, sL, sR = _score(c0), _score(cL), _score(cR)

    best = max((s0, 0), (sL, -1), (sR, +1), key=lambda t: t[0])
    best_score, best_k = best

    if best_k == 0:
        return c0

    # dovol posun jen pokud je zlepšení jasné
    if best_score - s0 >= min_gain:
        return cL if best_k < 0 else cR
    else:
        return c0

def lock_date_band_y(aligned_rgb, ref_rgb, band=(0.86, 0.93), xspan=(0.02, 0.98)):
    """
    Svislé 'zacvaknutí' na spodní neperiodický pruh 'DATUM/ON/OFF'.
    Malý jemný posun v ose Y, který stabilizuje stránky s jinou svislou dilatací.
    """
    ref_h, ref_w = ref_rgb.shape[:2]
    y0 = int(band[0]*ref_h); y1 = int(band[1]*ref_h)
    x0 = int(xspan[0]*ref_w); x1 = int(xspan[1]*ref_w)
    tpl = cv2.cvtColor(ref_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    g   = cv2.cvtColor(aligned_rgb[:, x0:x1], cv2.COLOR_RGB2GRAY)
    tpl = cv2.GaussianBlur(tpl, (3,3), 0)
    g   = cv2.GaussianBlur(g,   (3,3), 0)
    res = cv2.matchTemplate(g, tpl, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    yy = max_loc[1]
    # posuň tak, aby pás ležel na stejné Y pozici jako v referenci
    dy = yy - y0
    if abs(dy) <= 6:  # jen jemná korekce (do ~6 px)
        M = np.float32([[1,0,0],[0,1,-dy]])
        return cv2.warpAffine(aligned_rgb, M, (aligned_rgb.shape[1], aligned_rgb.shape[0]),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
    return aligned_rgb


def lock_left_bar(aligned_rgb, ref_rgb, search_px=260):
    """
    Najde přesnou X-pozici levého neperiodického pruhu (HODINA)
    a horizontálně ji 'zacvakne' tak, aby seděla jako v referenci.
    Dělá pouze jemný posun v rozsahu ±search_px (na rozšířeném canvase).
    """
    ref_h, ref_w = ref_rgb.shape[:2]
    # výřez pruhu HODINA z referenční šablony (neperiodický motiv)
    x0 = int(0.00*ref_w); x1 = int(0.09*ref_w)        # úzký, ale dostatečný
    y0 = int(0.10*ref_h); y1 = int(0.90*ref_h)
    tpl = cv2.cvtColor(ref_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    th, tw = tpl.shape[:2]

    # rozšířený canvas pro testování posunu vlevo/vpravo
    P = max(estimate_strip_period(ref_rgb), 160)      # pojistka na min. periodu
    margin = max(search_px, int(1.25*P))
    canvas = np.full((ref_h, ref_w + 2*margin, 3), 255, np.uint8)
    canvas[:, margin:margin+ref_w] = aligned_rgb

    roi = canvas[y0:y1, :]                             # hledáme jen ve stejné výšce
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    res  = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)

    # teoretická správná X-pozice levého okraje v canvasu
    exp_x = margin + x0

    # hledáme jen v okně ±margin kolem exp_x
    xL = max(0, exp_x - margin); xR = min(gray.shape[1] - tw, exp_x + margin)
    res_win = res[:, xL:xR]
    _, _, _, max_loc = cv2.minMaxLoc(res_win)
    best_x = xL + max_loc[0]

    # vyřízni výsledný obraz tak, aby HODINA seděla na stejné X jako v referenci
    shift = best_x - x0
    out = canvas[:, shift:shift+ref_w]
    if out.shape[1] != ref_w or out.shape[0] != ref_h:
        # nouzovka (nemělo by nastat)
        out2 = np.full((ref_h, ref_w, 3), 255, np.uint8)
        h = min(ref_h, out.shape[0]); w = min(ref_w, out.shape[1])
        out2[:h, :w] = out[:h, :w]
        out = out2
    return out



def _proj_x(img):
    g = cv2.Sobel(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_32F, 1, 0, ksize=3)
    g = cv2.GaussianBlur(np.abs(g), (1, 31), 0)
    return g.sum(axis=0)

def _proj_y(img):
    g = cv2.Sobel(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_32F, 0, 1, ksize=3)
    g = cv2.GaussianBlur(np.abs(g), (31, 1), 0)
    return g.sum(axis=1)

def _best_shift_1d(a, b, max_shift=40):
    # vrátí integer shift s (a posunout o -s, aby sedělo k b); robustní korelace
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    best_s, best_r = 0, -1.0
    for s in range(-max_shift, max_shift + 1):
        if s < 0:
            aa = a[-s:]; bb = b[:len(aa)]
        else:
            aa = a[:len(a)-s]; bb = b[s:s+len(aa)]
        if len(aa) < 50:  # příliš krátké okno nehodnotíme
            continue
        r = float(np.correlate(aa, bb) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-6))
        if r > best_r:
            best_r, best_s = r, s
    return best_s

def snap_guides(aligned_rgb, ref_rgb, max_shift=40):
    """Doladí čistý posun (dx,dy) tak, aby linie mřížky seděly na referenci."""
    ax = _proj_x(aligned_rgb); rx = _proj_x(ref_rgb)
    ay = _proj_y(aligned_rgb); ry = _proj_y(ref_rgb)
    sx = _best_shift_1d(ax, rx, max_shift=max_shift)
    sy = _best_shift_1d(ay, ry, max_shift=max_shift)
    if sx == 0 and sy == 0:
        return aligned_rgb
    M = np.float32([[1, 0, -sx], [0, 1, -sy]])
    shifted = cv2.warpAffine(aligned_rgb, M,
                             (aligned_rgb.shape[1], aligned_rgb.shape[0]),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
    return shifted



def align_by_orb_homography(src_rgb: np.ndarray, ref_rgb: np.ndarray):
    src_g = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY)
    ref_g = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)

    orb = cv2.ORB_create(nfeatures=6000, scaleFactor=1.2, nlevels=8, edgeThreshold=12)
    k1, d1 = orb.detectAndCompute(src_g, None)
    k2, d2 = orb.detectAndCompute(ref_g, None)
    if d1 is None or d2 is None: return None, None, False

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(d1, d2, k=2)
    good = [m for m, n in matches if m.distance < 0.72*n.distance]
    if len(good) < 30: return None, None, False

    pts1 = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    pts2 = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 2.5, maxIters=5000, confidence=0.997)
    if H is None: return None, None, False
    return None, H, True  # vracíme jen H; warp provedeme bezpečně jinde

def align_by_ecc_affine(src_rgb: np.ndarray, ref_rgb: np.ndarray):
    """ECC fallback (affine)."""
    src = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY)
    ref = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    src_f = src.astype(np.float32) / 255.0
    ref_f = ref.astype(np.float32) / 255.0

    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(
            ref_f, src_f, warp, cv2.MOTION_AFFINE,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
            inputMask=None, gaussFiltSize=5
        )
    except cv2.error:
        return None, None, False

    h, w = ref.shape
    aligned = cv2.warpAffine(src_rgb, warp, (w, h), flags=cv2.INTER_LINEAR)
    return aligned, warp, True

# ---------- full pipeline for one page ----------

def preprocess_single(page_path: Path, template_path: Path) -> np.ndarray:
    ref = imread_rgb(template_path)
    src0 = imread_rgb(page_path)

    # --- NEW: drobný deskew podle svislých linií (p04 mívá ~1°) ---
    src0, tilt_deg = deskew_small_angle(src0, limit_deg=3.0)

    # 0/90/180/270 + ORB
    best = None
    for angle, rot in try_rotations(src0).items():
        src = rot(src0)
        _, H, ok = align_by_orb_homography(src, ref)
        if ok:
            best = (src, H)
            break

    if best is None:
        # --- Fallback (bez ORB) ---
        # zmenšíme/rozměříme na velikost ref a přidáme bezpečný rám
        src = cv2.resize(src0, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        padded = cv2.copyMakeBorder(src, PAD, PAD, PAD, PAD,
                                    cv2.BORDER_CONSTANT, value=(255,255,255))
        # 1) templ-match v omezeném okně kolem očekávané pozice
        aligned = refine_translation_templ(padded, ref, pad=PAD, search_scale=0.45)
        aligned = refine_translation_anchor_dual(aligned, ref, pad=PAD, margin_xy=280)

        # >>> NEW: disambiguace o ± jeden proužek
        P = estimate_strip_period(ref)
        if P and P > 0:
            ref_h, ref_w = ref.shape[:2]
            H, W = aligned.shape[:2]
            canvas = np.full((ref_h, ref_w + 4 * P, 3), 255, np.uint8)  # širší plátno
            canvas[:, 2 * P:2 * P + ref_w] = aligned
            x_rel, y_rel = choose_best_periodic_shift(canvas, ref, 2 * P, 0, P,
                    k_candidates = (-1, 0, 1),  # víc konzervativní
                    min_gain = 0.07)  # skok jen při jasném zisku
            aligned = canvas[:, x_rel:x_rel + ref_w]

        aligned = snap_guides(aligned, ref, max_shift=40)
        aligned = final_guard_fix(aligned, ref, min_gain=0.06)
        aligned = lock_left_bar(aligned, ref)  # tvrdé „přicvaknutí“ HODINA
        aligned = lock_date_band_y(aligned, ref)


    else:
        # --- ORB homografie ---
        src, H = best
        warped_big = warp_with_padding(src, H, (ref.shape[1], ref.shape[0]), pad=PAD)
        # 1) templ-match v okně
        aligned = refine_translation_templ(warped_big, ref, pad=PAD, search_scale=0.45)
        aligned = refine_translation_anchor_dual(aligned, ref, pad=PAD, margin_xy=280)

        # >>> NEW: disambiguace o ± jeden proužek
        P = estimate_strip_period(ref)  # už ji máš v souboru
        if P and P > 0:
            ref_h, ref_w = ref.shape[:2]
            # tip aktuálního x0,y0 zjistíme tak, že vyhledáme pozici aligned v rámci canvase:
            # vezmeme "okno" o velikosti ref přes celý aligned a použijeme stejný výpočet jako v anchoru
            # ale jednodušeji: posuneme obraz „virtuálně“ – uděláme tři kandidáty a vybereme nejlepší
            # -> provedeme volbu přímo nad pixely (bez dalšího warpování)
            # získáme aktuální odhad x0,y0 tak, že přicvakneme k hranám obrazu:
            H, W = aligned.shape[:2]
            x0_guess, y0_guess = 0, 0  # aligned je už vyříznutý na velikost ref
            # zkus posuny ±P na „plátně“ tak, že vyrobíme širší canvas a vyřízneme s posunem:
            canvas = np.full((ref_h, ref_w + 2 * P, 3), 255, np.uint8)
            canvas[:, P:P + ref_w] = aligned
            # kandidáti: -P, 0, +P
            best_x_rel, y0_new = choose_best_periodic_shift(canvas, ref, P, 0, P, k_candidates=(-1, 0, 1))
            aligned = canvas[:, best_x_rel:best_x_rel + ref_w]

        aligned = snap_guides(aligned, ref, max_shift=40)
        aligned = final_guard_fix(aligned, ref, min_gain=0.06)
        aligned = lock_left_bar(aligned, ref)

    # fotometrie
    out = gray_world_white_balance(aligned)
    out = clahe_luminance(out, clip=2.2, tile=(8, 8))
    out = gamma_correct(out, gamma=0.96)
    out = denoise_bilateral(out)
    return out



# ---------- batch ----------

import numpy as np, cv2


def suppress_grid_and_boost_marks(image, image_path=None):
    # 1. Převod na stupně šedi
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    # 2. Binarizace (Otsu) a invertování -> křížky a čáry bílé, pozadí černé
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary_inv = cv2.bitwise_not(binary)

    # 3. Detekce vodorovných a svislých linek mřížky morfologickým otevřením
    # Nastavení velikosti struktur. elementů (např. 1xN pro vertikální, Nx1 pro horizontální čáry)
    h_kernel_len = max(10, binary_inv.shape[1] // 50)  # odhad délky podle šířky obrazu
    v_kernel_len = max(10, binary_inv.shape[0] // 50)  # odhad délky podle výšky obrazu
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_kernel_len, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_kernel_len))
    # Morfologické otevření pro získání linek
    horiz_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, horiz_kernel, iterations=1)
    vert_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, vert_kernel, iterations=1)
    # Kombinace horiz. a vert. linek do jedné masky mřížky
    grid_mask = cv2.bitwise_or(horiz_lines, vert_lines)
    # Volitelně rozšíření masky mřížky (dilatace), aby pokryla i ne zcela souvislé/nezarovnané čáry
    grid_mask = cv2.dilate(grid_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    # 4. Odstranění čar mřížky z šedého obrazu (nastavení těchto pixelů na bílo)
    gray_no_grid = gray.copy()
    gray_no_grid[grid_mask == 255] = 255  # předpoklad: pozadí a nepotisknuté oblasti jsou bílé (255)

    # 5. Získání masky křížků odečtením mřížky od binárního obrazu s objekty
    # (tj. vezmeme vše, co zůstalo z invertovaného binárního obrazu po odfiltrování linek mřížky)
    crosses_mask = cv2.bitwise_and(binary_inv, cv2.bitwise_not(grid_mask))
    # Pročištění a zvýraznění masky křížků:
    # - Vyplnění drobných mezer (morfologické uzavření malým jádrem)
    crosses_mask = cv2.morphologyEx(crosses_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                                    iterations=1)
    # - Odstranění malých komponent (šumu) pomocí prahování oblasti kontur
    contours, _ = cv2.findContours(crosses_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        if cv2.contourArea(cnt) < 20:  # prahová hodnota plochy (v pixelech) pro odstranění drobných bodů
            cv2.drawContours(crosses_mask, [cnt], -1, 0, -1)

    # 6. Vytvoření výstupního barevného obrazu (RGB) a vybarvení křížků červeně
    output_rgb = cv2.cvtColor(gray_no_grid, cv2.COLOR_GRAY2BGR)  # 3kanálový obraz s šedým pozadím
    output_rgb[np.where(crosses_mask == 255)] = (0, 0, 255)  # nastavení červené barvy (BGR) pro pixely křížků

    # 7. Návrat výsledného RGB obrazu (volitelně lze vrátit i masku křížků)
    import json
    with open("config/rois.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
        rois = cfg.get("rois", [])

    def draw_rois(img_rgb, rois, color=(0, 255, 0), thickness=1):
        for r in rois:
            name = r.get("name", "")
            typ = r.get("type", "checkbox")
            x, y, w, h = r["bbox"]
            color = (0, 0, 255) if typ == "date" or name.startswith("date") else (0, 255, 0)
            cv2.rectangle(output_rgb, (x, y), (x + w, y + h), color, 1)
        return img_rgb

    output_rgb = draw_rois(output_rgb, rois)



    return output_rgb

def thicken_diagonal_strokes(img_rgb, dilate_iters=1, erode_back=True):
    """
    Zesílí diagonální tahy (45° a 135°) bez zvětšení H/V linek.
    Vstup = RGB po 2. stupni (mřížka potlačená).
    """
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # binární "ink mask" – citlivější prahování (inkoust tmavý)
    thr = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    thr = cv2.medianBlur(thr, 3)

    # diagonální SE (5×5) pro oba směry
    se45  = np.array([[0,0,0,0,1],
                      [0,0,0,1,0],
                      [0,0,1,0,0],
                      [0,1,0,0,0],
                      [1,0,0,0,0]], np.uint8)
    se135 = np.flip(se45, axis=1).copy().astype(np.uint8)

    # dilatace pouze diagonálně
    ink = thr.copy()
    for _ in range(max(1, dilate_iters)):
        ink = cv2.dilate(ink, se45,  iterations=1)
        ink = cv2.dilate(ink, se135, iterations=1)

    # malý "rollback", aby tahy nerostly přespříliš
    if erode_back:
        cross3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
        ink = cv2.erode(ink, cross3, 1)

    # smíchání zpět – pixel s inkoustem trochu stmavíme
    g2 = g.astype(np.float32)
    mask = (ink > 0).astype(np.float32)
    g2 = np.clip(g2*(1.0 - 0.15*mask) + 20.0*mask, 0, 255).astype(np.uint8)

    return cv2.cvtColor(g2, cv2.COLOR_GRAY2RGB)






    




def preprocess_all(
    pages_dir="pages",
    template_path="pages/IPDdiaries_scan_p01.png",
    out_dir1="preprocessed_pages",      # 1. stupeň
    out_dir2="preprocessed_pages_2",    # 2. stupeň
    suffix1="_pp",
    suffix2="_pp2"
):
    pages_dir = Path(pages_dir)
    template_path = Path(template_path)
    out_dir1 = Path(out_dir1)
    out_dir2 = Path(out_dir2)
    ensure_dir(out_dir1)
    ensure_dir(out_dir2)

    ref = imread_rgb(template_path)

    page_files = sorted([p for p in pages_dir.glob("*.png")])
    if not page_files:
        raise RuntimeError(f"No PNG pages found in {pages_dir}")

    for p in page_files:
        try:
            # --- 1. stupeň: zarovnání + fotometrie ---
            out1 = preprocess_single(p, template_path)
            out1_name = p.stem + suffix1 + ".png"
            imwrite_rgb(out_dir1 / out1_name, out1)

            # --- 2. stupeň: odstranění mřížky a zvýraznění křížků ---
            out2 = suppress_grid_and_boost_marks(out1, image_path=p)
            out2_name = p.stem + suffix2 + ".png"
            imwrite_rgb(out_dir2 / out2_name, out2)

            print(f"[OK] {p.name} -> {out1_name} + {out2_name}")

        except Exception as e:
            print(f"[FAIL] {p.name}: {e}")

if __name__ == "__main__":
    preprocess_all()
