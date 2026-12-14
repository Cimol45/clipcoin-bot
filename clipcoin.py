import json
import os
import requests
import cv2
import numpy as np
import itertools
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import time
import random
import sys
import base64
import shutil

# --- KODE WARNA UNTUK TERMUX ---
C_GREEN = '\033[92m'
C_RED = '\033[91m'
C_YELLOW = '\033[93m'
C_CYAN = '\033[96m'
C_MAGENTA = '\033[95m'
C_BOLD = '\033[1m'
C_RESET = '\033[0m'

# ============ ICON SOLVER (inlined) ============
def _read_image(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        b, g, r, a = cv2.split(img)
        alpha = a.astype(np.float32) / 255.0
        white = np.full_like(b, 255, dtype=np.float32)
        b = b.astype(np.float32) * alpha + white * (1 - alpha)
        g = g.astype(np.float32) * alpha + white * (1 - alpha)
        r = r.astype(np.float32) * alpha + white * (1 - alpha)
        img = cv2.merge([b, g, r]).astype(np.uint8)
    elif img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _mask_light_bg(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    return mask


def _mask_dark_bg(img):
    # Ikon berwarna terang di latar gelap bertekstur:
    # ambil piksel yang cukup terang DAN cukup berwarna, lalu bersihkan noise kecil.
    b, g, r = cv2.split(img)
    max_ch = np.maximum(np.maximum(r, g), b)
    min_ch = np.minimum(np.minimum(r, g), b)
    bright = max_ch > 75
    colorful = (max_ch.astype(np.int16) - min_ch.astype(np.int16)) > 25
    mask = ((bright & colorful) | (max_ch > 120)).astype(np.uint8) * 255
    # buang border 2px
    mask[:2, :] = 0; mask[-2:, :] = 0; mask[:, :2] = 0; mask[:, -2:] = 0
    return mask


def _to_mask(img, dark_bg=None):
    if dark_bg is None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        dark_bg = float(np.median(corners)) < 100
    return _mask_dark_bg(img) if dark_bg else _mask_light_bg(img)


def _trim_mask(mask, pad=2):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None, None
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    if (x1 - x0) < 6 or (y1 - y0) < 6:
        return None, None
    h, w = mask.shape
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad); y1 = min(h, y1 + pad)
    return mask[y0:y1, x0:x1], (x0, y0, x1, y1)


def _largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def split_queue(queue_path, n=3):
    img = _read_image(queue_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    templates = []
    for i in range(n):
        x0 = int(round(i * w / n)); x1 = int(round((i + 1) * w / n))
        seg = img[:, x0:x1]
        mask = _mask_light_bg(seg)
        trimmed, _ = _trim_mask(mask)
        if trimmed is None:
            print(f"[icon_solver] template {i} kosong")
            return None
        contour = _largest_contour(trimmed)
        if contour is None:
            print(f"[icon_solver] template {i} tanpa contour")
            return None
        templates.append({"mask": trimmed, "contour": contour})
    return templates


def _segment_standard(main_img, min_area=100, max_area=3000):
    mask = _mask_dark_bg(main_img)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    icons = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 10 or h < 10 or w > 75 or h > 75:
            continue
        sub = mask[y:y+h, x:x+w].copy()
        trimmed, offset = _trim_mask(sub, pad=1)
        if trimmed is None:
            continue
        cnt2 = _largest_contour(trimmed)
        if cnt2 is None:
            continue
        ox, oy = offset[0], offset[1]
        cx = x + ox + trimmed.shape[1] / 2.0
        cy = y + oy + trimmed.shape[0] / 2.0
        icons.append({
            "bbox": (x, y, w, h),
            "center": (cx, cy),
            "mask": trimmed,
            "contour": cnt2,
            "area": area,
        })
    icons.sort(key=lambda d: -d["area"])
    return icons


def _segment_by_color(main_img, min_area=90, max_area=3200, k_clusters=5):
    """Pisahkan ikon berdasarkan warna (chromaticity K-Means)."""
    mask = _mask_dark_bg(main_img)
    ys, xs = np.where(mask > 0)
    if len(xs) < 80:
        return []

    rgb = cv2.cvtColor(main_img, cv2.COLOR_BGR2RGB)
    pixels = rgb[ys, xs].astype(np.float32)
    denom = pixels.sum(axis=1, keepdims=True) + 1e-6
    chroma = pixels[:, :2] / denom  # r/sum, g/sum

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, labels, _ = cv2.kmeans(chroma, k_clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()

    icons = []
    for k in range(k_clusters):
        sel = labels == k
        if int(sel.sum()) < 30:
            continue
        cmask = np.zeros(mask.shape, dtype=np.uint8)
        cmask[ys[sel], xs[sel]] = 255
        cmask = cv2.morphologyEx(cmask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
        contours, _ = cv2.findContours(cmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 10 or h < 10 or w > 80 or h > 80:
                continue
            sub = cmask[y:y+h, x:x+w].copy()
            trimmed, offset = _trim_mask(sub, pad=1)
            if trimmed is None:
                continue
            cnt2 = _largest_contour(trimmed)
            if cnt2 is None:
                continue
            ox, oy = offset[0], offset[1]
            cx = x + ox + trimmed.shape[1] / 2.0
            cy = y + oy + trimmed.shape[0] / 2.0
            icons.append({
                "bbox": (x, y, w, h),
                "center": (cx, cy),
                "mask": trimmed,
                "contour": cnt2,
                "area": area,
            })
    icons.sort(key=lambda d: -d["area"])
    return icons


def _segment_main_icons(main_img, min_area=120, max_area=9000):
    icons = _segment_standard(main_img)
    too_big = any((ic["bbox"][2] > 75 or ic["bbox"][3] > 75) for ic in icons)
    if len(icons) < 3 or too_big:
        alt = _segment_by_color(main_img)
        if len(alt) > len(icons) or (len(alt) >= 3 and too_big):
            icons = alt
    icons = icons[:5]
    try:
        cv2.imwrite(os.path.expanduser("~/captcha_main_mask.png"), _mask_dark_bg(main_img))
    except Exception:
        pass
    return icons


def solve_icon_captcha(queue_path, main_path, n_clicks=3, debug=True):
    templates = split_queue(queue_path, n_clicks)
    main_img = _read_image(main_path)
    if not templates or main_img is None:
        print("[icon_solver] gagal load queue/main")
        return None

    icons = _segment_main_icons(main_img)
    print(f"[icon_solver] main icons ditemukan: {len(icons)}")
    for j, ic in enumerate(icons):
        print(f"   icon{j}: bbox={ic['bbox']} center=({ic['center'][0]:.1f},{ic['center'][1]:.1f}) area={ic['area']:.0f}")

    if len(icons) < n_clicks:
        print(f"[icon_solver] ikon kurang ({len(icons)} < {n_clicks})")
        return None

    cost = np.zeros((n_clicks, len(icons)), dtype=np.float32)
    for i, tpl in enumerate(templates):
        for j, ic in enumerate(icons):
            # matchShapes: rotation + scale invariant; makin kecil makin mirip
            cost[i, j] = cv2.matchShapes(tpl["contour"], ic["contour"], cv2.CONTOURS_MATCH_I1, 0.0)

    best_perm = None
    best_total = float("inf")
    for perm in itertools.permutations(range(len(icons)), n_clicks):
        total = sum(float(cost[i, perm[i]]) for i in range(n_clicks))
        if total < best_total:
            best_total = total
            best_perm = perm

    if debug:
        print("[icon_solver] cost matrix (matchShapes, kecil=mirip):")
        for i in range(n_clicks):
            print(f"  tpl{i}: " + ", ".join(f"{cost[i, j]:.3f}" for j in range(len(icons))))
        print(f"[icon_solver] assignment={best_perm} total={best_total:.3f}")

    results = []
    for i, j in enumerate(best_perm):
        cx, cy = icons[j]["center"]
        results.append((int(round(cx)), int(round(cy))))
        print(f"[icon_solver] tpl{i} -> icon{j} center={results[-1]} cost={cost[i, j]:.3f}")

    if debug:
        try:
            ann = main_img.copy()
            colors = [(0, 255, 255), (0, 165, 255), (255, 0, 255)]
            for j, ic in enumerate(icons):
                x, y, w, h = ic["bbox"]
                cv2.rectangle(ann, (x, y), (x+w, y+h), (80, 80, 80), 1)
            for i, (cx, cy) in enumerate(results):
                cv2.circle(ann, (cx, cy), 16, colors[i % 3], 2)
                cv2.putText(ann, str(i+1), (cx-8, cy+6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            out = os.path.expanduser("~/captcha_annotated.jpg")
            cv2.imwrite(out, ann)
            print(f"[icon_solver] annotated: {out}")
            # salin ke Download untuk dilihat di galeri
            try:
                import shutil
                shutil.copy(out, "/sdcard/Download/captcha_annotated.jpg")
            except Exception:
                pass
        except Exception as e:
            print(f"[icon_solver] gagal simpan annotated: {e}")

    return results

# ============ AUTO-UPDATE CONFIG ============
UPDATE_BASE_URL = "https://raw.githubusercontent.com/Cimol45/clipcoin-bot/main/"
BOT_VERSION = "1.0.1"
VERSION_FILE = "version.json"
_AUTO_UPDATE_LOCK = ".clipcoin_update.lock"


def _sha256_bytes(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def check_and_update() -> bool:
    if os.environ.get("AUTO_UPDATE", "1") == "0":
        return False

    base_dir = os.path.dirname(os.path.abspath(__file__))
    lock_path = os.path.join(base_dir, _AUTO_UPDATE_LOCK)

    if os.path.exists(lock_path):
        try:
            with open(lock_path) as f:
                rec = f.read().strip()
            if rec == BOT_VERSION:
                os.remove(lock_path)
            else:
                return False
        except Exception:
            pass

    try:
        meta = requests.get(UPDATE_BASE_URL + VERSION_FILE, timeout=10).json()
    except Exception as e:
        print(f"{C_YELLOW}[update] cek versi gagal: {e}{C_RESET}")
        return False

    remote_version = str(meta.get("version") or "").strip()
    if not remote_version or remote_version == BOT_VERSION:
        return False

    print(f"{C_CYAN}[update] versi baru: {BOT_VERSION} -> {remote_version}{C_RESET}")

    files_map = meta.get("files") or {}
    hashes = meta.get("sha256") or {}
    payload = {}

    for fname in ["clipcoin.py"]:
        url = files_map.get(fname) or (UPDATE_BASE_URL + fname)
        expected = hashes.get(fname)
        try:
            data = requests.get(url, timeout=30).content
        except Exception as e:
            print(f"{C_YELLOW}[update] {fname} gagal unduh: {e}{C_RESET}")
            return False

        if expected and _sha256_bytes(data) != expected:
            print(f"{C_YELLOW}[update] {fname} sha256 tidak cocok{C_RESET}")
            return False

        try:
            compile(data.decode("utf-8"), fname, "exec")
        except (SyntaxError, UnicodeDecodeError) as e:
            print(f"{C_YELLOW}[update] {fname} syntax error: {e}{C_RESET}")
            return False

        payload[fname] = data

    for fname, data in payload.items():
        local = os.path.join(base_dir, fname)
        if os.path.exists(local):
            try:
                os.replace(local, local + ".old")
            except Exception:
                pass
        _atomic_write(local, data)
        print(f"{C_GREEN}[update] {fname} diperbarui{C_RESET}")

    try:
        with open(lock_path, "w") as f:
            f.write(remote_version)
    except Exception:
        pass

    print(f"{C_CYAN}[update] restart...{C_RESET}")
    time.sleep(1)
    os.execv(sys.executable, [sys.executable] + sys.argv)
    return True


# --- KONFIGURASI TARGET ---
BASE_URL = "https://clipcoin.pro"
COOKIE_FILE = "clipcoin_cookies.json" 
COOKIE_BAK = "clipcoin_cookies.bak"
def _detect_captcha_path():
    candidates = [
        "/sdcard/Download/captcha_clipcoin.jpg",
        "/storage/emulated/0/Download/captcha_clipcoin.jpg",
        os.path.expanduser("~/captcha_clipcoin.jpg"),
    ]
    for path in candidates:
        try:
            d = os.path.dirname(path)
            if d and not os.path.isdir(d):
                continue
            with open(path, "wb") as f:
                pass
            os.remove(path)
            return path
        except Exception:
            continue
    return os.path.expanduser("~/captcha_clipcoin.jpg")

CAPTCHA_FILE = _detect_captcha_path()

HEADERS = {
    "host": "clipcoin.pro",
    "sec-ch-ua": '"Chromium";v="137", "Not/A)Brand";v="24"',
    "accept": "application/json, text/plain, */*",
    "content-type": "application/x-www-form-urlencoded",
    "sec-ch-ua-mobile": "?1",
    "user-agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/137.0.0.0 Mobile Safari/537.36",
    "sec-ch-ua-platform": '"Android"',
    "origin": "https://clipcoin.pro",
    "sec-fetch-site": "same-origin",
    "sec-fetch-mode": "cors",
    "sec-fetch-dest": "empty",
    "referer": "https://clipcoin.pro/home",
}

FINGERPRINT = {
    "fin[videoCard][vendor]": "Google Inc. (ARM)",
    "fin[videoCard][renderer]": "ANGLE (ARM, Mali-G52 MC2, OpenGL ES 3.2)",
    "fin[viewPort][h]": "660", "fin[viewPort][w]": "360",
    "fin[viewPort][hM]": "800", "fin[viewPort][wM]": "360",
    "fin[platform]": "Linux armv81", "fin[dpr]": "3",
    "fin[multi][speakers]": "1", "fin[multi][micros]": "1",
    "fin[multi][webcams]": "2", "fin[multi][devices]": "1",
    "fin[ori][alpha]": "183.9", "fin[ori][beta]": "144",
    "fin[ori][gamma]": "-56.6", "fin[ori][is]": "1",
    "fin[v]": "2.8", "fin[cl][x]": "296", "fin[cl][y]": "547",
    "fin[webDef]": "false", "fin[navName]": "Navigator",
    "fin[touch]": "true", "fin[c]": "137", "fin[memory]": "4",
    "fin[concur]": "8", "fin[en][ar]": "", "fin[en][b]": "137",
    "fin[en][m]": "Infinix X663B", "fin[en][p]": "Android",
    "fin[en][pv]": "11.0.0", "fin[bat][charging]": "0",
    "fin[bat][lvl]": "0.13", "fin[x][gl][tc]": "astc,etc,etc1",
    "fin[x][gl][n]": "24", "fin[x][gl][h]": "9fb7d652",
    "fin[x][gl][p]": "4096|8192|8192|1024|1024|31|16|4095.9375|23",
    "fin[x][tp][t]": "touch", "fin[x][tp][pr]": "1",
    "fin[x][tp][w]": "2", "fin[x][tp][h]": "2",
    "fin[x][tp][d]": "150", "fin[x][tp][tr]": "1",
    "fin[x][mq][f]": "0", "fin[x][mq][hv]": "0",
    "fin[x][mq][c]": "1", "fin[x][mq][mt]": "5",
    "fin[x][mo][n]": "2324", "fin[x][mo][g]": "9.932",
    "fin[x][mo][s]": "0.2733", "fin[x][mo][z]": "0",
    "fin[x][tz][z]": "Asia/Jakarta", "fin[x][tz][o]": "-420",
    "fin[x][tz][l]": "id-ID,en-US,id", "fin[x][au][wd]": "0",
    "fin[x][au][cdc]": "0", "fin[x][au][cdp]": "0",
    "fin[x][au][mv]": "5", "fin[x][au][mt]": "1115",
    "fin[x][cn][t]": "wifi", "fin[x][cn][e]": "3g",
    "fin[x][cn][r]": "450", "fin[x][cn][d]": "1.35",
    "fin[x][bt][ct]": "-1", "fin[x][bt][dt]": "362",
    # "fin[rt][4]" akan diisi otomatis di bawah
    "fin[rt][s]": "ok", "fin[rt][h]": "l", "fin[rt][ms]": "549"
}

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def get_public_ip():
    """Mengambil IP publik saat ini agar sinkron dengan server."""
    try:
        r = requests.get("https://api.ipify.org?format=json", timeout=5)
        ip = r.json().get("ip")
        print(f"{C_CYAN}[i] IP Address terdeteksi: {ip}{C_RESET}")
        return ip
    except:
        print(f"{C_YELLOW}[!] Gagal mendeteksi IP, menggunakan IP default.{C_RESET}")
        return "202.136.82.107"

def save_cookies(session, reason=""):
    cookies_dict = session.cookies.get_dict()
    if os.path.exists(COOKIE_FILE):
        try: shutil.copy(COOKIE_FILE, COOKIE_BAK)
        except: pass
    with open(COOKIE_FILE, "w") as f:
        json.dump(cookies_dict, f, indent=4)
    if reason:
        print(f"{C_CYAN}[i] Cookie diperbarui otomatis ({reason}).{C_RESET}")

def setup_cookie():
    clear_screen()
    print(f"{C_CYAN}=================================================={C_RESET}")
    print(f"{C_BOLD}{C_MAGENTA}       SETUP COOKIE CLIPCOIN       {C_RESET}")
    print(f"{C_CYAN}=================================================={C_RESET}\n")
    print("Paste cookie dari browser (format: cc-theme=system; hash=xxx; signed=1; i18n_language=en)")
    
    raw_cookie = input(f"\n{C_GREEN}➤ Paste Cookie: {C_RESET}")
    
    if not raw_cookie.strip():
        print(f"{C_RED}[!] Cookie kosong. Batal.{C_RESET}")
        return False

    cookies = {}
    for part in raw_cookie.replace('\n', ';').split(';'):
        part = part.strip()
        if '=' in part:
            key, value = part.split('=', 1)
            cookies[key.strip()] = value.strip()

    with open(COOKIE_FILE, "w") as f:
        json.dump(cookies, f, indent=4)
    
    print(f"\n{C_GREEN}[✓] Berhasil membuat '{COOKIE_FILE}' dengan {len(cookies)} cookie.{C_RESET}")
    time.sleep(2)
    return True

def load_session():
    if not os.path.exists(COOKIE_FILE):
        if not setup_cookie(): return None

    with open(COOKIE_FILE, "r") as f:
        cookies = json.load(f)

    session = requests.Session()
    session.headers.update(HEADERS)
    session.cookies.update(cookies)

    retry = Retry(
        total=4,
        connect=4,
        read=3,
        status=3,
        status_forcelist=[429, 500, 502, 503, 504],
        backoff_factor=1.2,
        allowed_methods=["POST", "GET"],
        respect_retry_after_header=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

def get_balance(session):
    try:
        r = session.post(f"{BASE_URL}/api/user/", data={"method": "dashboard"}, timeout=(5, 20))
        if r.status_code in [401, 403]:
            return "AUTH_ERROR", "HTTP 401/403 (Diblokir/Unauthorized)"
        if r.status_code == 200:
            try:
                json_data = r.json()
            except:
                return "ERROR", "Server merespons HTML (Cloudflare Block)."
                
            if json_data.get("status") == "data" and "image" in json_data.get("data", {}):
                 return "CAPTCHA", "Server meminta CAPTCHA saat login."
                 
            if json_data.get("status") == "error":
                return "AUTH_ERROR", f"Pesan server: {json_data.get('message')}"
                
            save_cookies(session)
            return "SUKSES", json_data.get("data", {}).get("user", {})
            
        return "ERROR", f"HTTP {r.status_code}: {r.text[:50]}"
    except Exception as e:
        return "ERROR", f"Koneksi error: {e}"



def solve_captcha_image(image_path):
    """Baca teks captcha pakai ddddocr."""
    try:
        import ddddocr
        ocr = ddddocr.DdddOcr(show_ad=False)
        with open(image_path, "rb") as f:
            img_bytes = f.read()
        result = ocr.classification(img_bytes)
        print(f"{C_CYAN}[i] OCR membaca: '{result}'{C_RESET}")
        return result.strip() if result else None
    except Exception as e:
        print(f"{C_RED}[!] OCR error: {e}{C_RESET}")
        return None


def verify_captcha(session, answer):
    """Kirim jawaban captcha ke server ClipCoin."""
    try:
        r = session.post(
            f"{BASE_URL}/api/user/captcha/check/",
            data={"captcha": answer, "refreshTask": "0"},
            timeout=(5, 20),
        )
        if r.status_code in [401, 403]:
            return "AUTH_ERROR"
        try:
            res = r.json()
        except Exception:
            print(f"{C_RED}[!] Server balas non-JSON: {r.text[:100]}{C_RESET}")
            return None
        if res.get("status") == "ok":
            return res
        if res.get("status") == "data" and "image" in res.get("data", {}):
            print(f"{C_YELLOW}[!] Captcha ditolak, gambar baru diminta.{C_RESET}")
            return None
        print(f"{C_YELLOW}[!] Captcha ditolak: {res.get('message', 'unknown')}{C_RESET}")
        return None
    except Exception as e:
        print(f"{C_RED}[!] Error verifikasi captcha: {e}{C_RESET}")
        return None


def handle_pending_captcha(session):
    """Selesaikan CAPTCHA pending saat ErrorTryAgain muncul."""
    try:
        r = session.post(f"{BASE_URL}/api/user/captcha/check/", data={"refreshTask": "0"}, timeout=(5, 20))
    except Exception as e:
        print(f"{C_YELLOW}[!] Pending check error: {e}{C_RESET}")
        return "UNKNOWN"

    if r.status_code in [401, 403]:
        return "AUTH_ERROR"

    try:
        res = r.json()
    except Exception:
        return "UNKNOWN"

    if res.get("status") == "ok":
        print(f"{C_CYAN}[i] Captcha pending sudah clear.{C_RESET}")
        return "CLEARED"

    if res.get("status") != "data":
        return "UNKNOWN"

    data = res.get("data") or {}
    if "image" not in data:
        return "UNKNOWN"

    print(f"{C_YELLOW}[i] Ada CAPTCHA pending — mencoba menyelesaikan...{C_RESET}")

    queue_b64 = data.get("queue")
    image_b64 = data.get("image")
    if not queue_b64 or not image_b64:
        return "UNKNOWN"

    try:
        with open(CAPTCHA_FILE, "wb") as f:
            f.write(base64.b64decode(image_b64))
        qpath = os.path.expanduser("~/captcha_queue.png")
        with open(qpath, "wb") as fq:
            fq.write(base64.b64decode(queue_b64))
    except Exception as e:
        print(f"{C_RED}[!] Gagal simpan pending: {e}{C_RESET}")
        return "UNKNOWN"

    try:
        coords = solve_icon_captcha(qpath, CAPTCHA_FILE, n_clicks=3)
    except Exception as e:
        print(f"{C_RED}[!] Solver error: {e}{C_RESET}")
        return "UNKNOWN"

    if not coords:
        print(f"{C_RED}[!] Solver gagal menentukan koordinat.{C_RESET}")
        return "UNKNOWN"

    form = {}
    for i, (x, y) in enumerate(coords):
        xx = int(x) - 1 if int(x) % 2 else int(x)
        yy = int(y) - 1 if int(y) % 2 else int(y)
        form[f"coor[{i}][x]"] = xx
        form[f"coor[{i}][y]"] = yy

    try:
        ra = session.post(f"{BASE_URL}/api/user/captcha/check/", data=form, timeout=(5, 20))
    except Exception as e:
        print(f"{C_RED}[!] Kirim coor pending error: {e}{C_RESET}")
        return "UNKNOWN"

    if ra.status_code in [401, 403]:
        return "AUTH_ERROR"

    try:
        ans = ra.json()
    except Exception:
        return "UNKNOWN"

    if ans.get("status") == "ok":
        reward = (ans.get("data") or {}).get("reward", 0)
        coins = (ans.get("data") or {}).get("coins", 0)
        print(f"{C_GREEN}[🎉] Pending CAPTCHA selesai! +{reward} | +{coins}{C_RESET}")
        save_cookies(session, "pending captcha selesai")
        return "SOLVED"

    return "UNKNOWN"


def process_task(session, current_ip):
    try:
        r_get = session.post(f"{BASE_URL}/api/user/tasks/", data={"method": "get"}, timeout=(5, 20))
        if r_get.status_code in [401, 403]: return "AUTH_ERROR"
        task_data = r_get.json().get("data", {})
        if not task_data or "id" not in task_data:
            print(f"{C_YELLOW}[!] Tidak ada tugas tersedia saat ini.{C_RESET}")
            return "LIMIT"
        task_id = task_data["id"]
        duration = int(task_data.get("duration", 8))
        print(f"{C_CYAN}» Dapat Tugas ID: {task_id} | Durasi: {duration} detik{C_RESET}")
    except Exception:
        print(f"{C_RED}[!] Gagal mengambil data tugas.{C_RESET}")
        return "ERROR"

    payload_start = {"TaskId": task_id}
    payload_start.update(FINGERPRINT) 
    
    # Masukkan IP terbaru ke dalam payload
    payload_start["fin[rt][4]"] = current_ip
    payload_start["fin[x][mo][n]"] = str(random.randint(1500, 3000))
    payload_start["fin[bat][lvl]"] = str(round(random.uniform(0.10, 0.99), 2))
    
    try:
        r_start = session.post(f"{BASE_URL}/api/user/tasks/start/", data=payload_start, timeout=(5, 20))
        if r_start.status_code in [401, 403]: return "AUTH_ERROR"
        
        start_res = r_start.json()
        if r_start.status_code != 200 or start_res.get("status") != "ok":
            msg = start_res.get("message", "Unknown Error")
            print(f"{C_RED}[!] Gagal start task: {msg}{C_RESET}")
            if msg == "ErrorTryAgain":
                print(f"{C_YELLOW}[i] ErrorTryAgain — cek pending CAPTCHA...{C_RESET}")
                h = handle_pending_captcha(session)
                if h == "AUTH_ERROR":
                    return "AUTH_ERROR"
                if h in ("SOLVED", "CLEARED"):
                    return "RETRY"
                print(f"{C_YELLOW}[i] Tidak ada pending CAPTCHA yang bisa diselesaikan.{C_RESET}")
            return "ERROR"
        save_cookies(session)
    except Exception:
        print(f"{C_RED}[!] Error koneksi saat start task.{C_RESET}")
        return "ERROR"

    print(f"{C_YELLOW}⏳ Menonton video ({duration + 1} detik)...{C_RESET}")
    time.sleep(duration + 1)

    print(f"{C_CYAN}» Mengklaim hadiah...{C_RESET}")
    try:
        r_claim = session.post(f"{BASE_URL}/api/user/captcha/check/", data={"refreshTask": "0"}, timeout=(5, 20))
        if r_claim.status_code in [401, 403]: return "AUTH_ERROR"
            
        claim_res = r_claim.json()
        
        if claim_res.get("status") == "data" and "image" in claim_res.get("data", {}):
            import json as _json
            for attempt in range(5):
                data = claim_res.get("data", {})
                _dump = {k: v for k, v in data.items() if k not in ("image", "queue")}
                print(f"{C_CYAN}[debug] data captcha (tanpa image/queue): {_json.dumps(_dump, ensure_ascii=False)}{C_RESET}")

                queue_b64 = data.get("queue")
                image_b64 = data.get("image")
                if not queue_b64 or not image_b64:
                    print(f"{C_RED}[!] response tidak memuat queue/image{C_RESET}")
                    return "CAPTCHA"

                try:
                    with open(CAPTCHA_FILE, "wb") as f:
                        f.write(base64.b64decode(image_b64))
                    queue_path = os.path.expanduser("~/captcha_queue.png")
                    with open(queue_path, "wb") as fq:
                        fq.write(base64.b64decode(queue_b64))
                except Exception as e:
                    print(f"{C_RED}[!] Gagal simpan gambar captcha: {e}{C_RESET}")
                    return "CAPTCHA"

                coords = solve_icon_captcha(queue_path, CAPTCHA_FILE, n_clicks=3)
                if not coords:
                    print(f"{C_RED}[!] Solver gagal menentukan koordinat (percobaan {attempt+1}/5), minta captcha baru...{C_RESET}")
                    try:
                        r_new2 = session.post(f"{BASE_URL}/api/user/captcha/check/", data={"refreshTask": "0"}, timeout=(5, 20))
                        claim_res = r_new2.json()
                        if claim_res.get("status") == "data" and "image" in claim_res.get("data", {}):
                            continue
                    except Exception:
                        pass
                    return "CAPTCHA"

                print(f"{C_CYAN}[i] Koordinat klik target: {coords}{C_RESET}")

                import json as _json
                import time as _time

                coor_list = [
                    {
                        "x": int(x) - 1 if int(x) % 2 else int(x),
                        "y": int(y) - 1 if int(y) % 2 else int(y),
                    }
                    for x, y in coords
                ]

                # Format PHP-style form-urlencoded:
                # coor[0][x]=166&coor[0][y]=24&coor[1][x]=32&coor[1][y]=80&coor[2][x]=34&coor[2][y]=124
                form_data = {}
                for idx_c, c in enumerate(coor_list):
                    form_data[f"coor[{idx_c}][x]"] = c["x"]
                    form_data[f"coor[{idx_c}][y]"] = c["y"]

                t0 = _time.time()
                try:
                    r_ans = session.post(
                        f"{BASE_URL}/api/user/captcha/check/",
                        data=form_data,
                        timeout=(5, 20),
                    )
                except Exception as e:
                    print(f"{C_RED}[!] Error kirim coor: {e}{C_RESET}")
                    return "ERROR"

                elapsed = _time.time() - t0
                if r_ans.status_code in [401, 403]:
                    return "AUTH_ERROR"

                try:
                    ans_res = r_ans.json()
                except Exception:
                    print(f"{C_RED}[!] Respon coor non-JSON: {r_ans.text[:200]}{C_RESET}")
                    return "ERROR"

                print(f"{C_CYAN}[debug] kirim coor ({elapsed:.2f}s) form: {form_data}{C_RESET}")
                print(f"{C_CYAN}[debug] respon coor: {_json.dumps(ans_res, ensure_ascii=False)[:300]}{C_RESET}")

                # Tangani limitIsOver: jangan spam, berhenti dengan jeda
                if ans_res.get("status") == "error" and ans_res.get("message") == "limitIsOver":
                    wait_s = 600
                    print(f"{C_YELLOW}[!] limitIsOver: tunggu {wait_s//60} menit lalu lanjut otomatis...{C_RESET}")
                    time.sleep(wait_s)
                    return "LIMIT"

                if ans_res.get("status") == "ok":
                    data_inner = ans_res.get("data", {}) or {}
                    reward = data_inner.get("reward", 0)
                    coins = data_inner.get("coins", 0)
                    print(f"{C_GREEN}{C_BOLD}[🎉] CAPTCHA SELESAI + KLAIM! +{reward} Saldo | +{coins} Koin{C_RESET}")
                    save_cookies(session, "captcha ikon selesai")
                    return "SUKSES"

                if "reward" in ans_res:
                    reward = ans_res.get("reward", 0)
                    coins = ans_res.get("coins", 0)
                    print(f"{C_GREEN}{C_BOLD}[🎉] CAPTCHA SELESAI + KLAIM! +{reward} Saldo | +{coins} Koin{C_RESET}")
                    save_cookies(session, "captcha ikon selesai")
                    return "SUKSES"

                if ans_res.get("status") == "data" and "image" in ans_res.get("data", {}):
                    print(f"{C_YELLOW}[i] Captcha baru diminta, ulangi percobaan...{C_RESET}")
                    claim_res = ans_res
                    continue

                msg = ans_res.get("message") or str(ans_res)[:200]
                print(f"{C_RED}[!] Captcha ditolak: {msg}{C_RESET}")
                return "CAPTCHA"

            return "CAPTCHA"

        if r_claim.status_code == 200 and claim_res.get("status") == "ok":
            reward = claim_res.get("data", {}).get("reward", 0)
            coins = claim_res.get("data", {}).get("coins", 0)
            print(f"{C_GREEN}{C_BOLD}[🎉] BERHASIL KLAIM! +{reward} Saldo | +{coins} Koin{C_RESET}")
            save_cookies(session, "klaim sukses")
            return "SUKSES"
        else:
            error_msg = claim_res.get("message") or r_claim.text[:100]
            print(f"{C_RED}[!] Gagal klaim: {error_msg}{C_RESET}")
            return "ERROR"
            
    except Exception as e:
        print(f"{C_RED}[!] Error saat klaim: {e}{C_RESET}")
        return "ERROR"

def main():
    clear_screen()
    try:
        check_and_update()
    except Exception as e:
        print(f"{C_YELLOW}[update] dilewati: {e}{C_RESET}")
    print(f"{C_CYAN}=================================================={C_RESET}")
    print(f"{C_BOLD}{C_MAGENTA}      🤖 BOT CLIPCOIN - AUTO WATCH 🤖      {C_RESET}")
    print(f"{C_CYAN}=================================================={C_RESET}\n")

    # Deteksi IP saat ini
    current_ip = get_public_ip()

    session = load_session()
    if not session: return
        
    status, data = get_balance(session)
    
    if status == "AUTH_ERROR" or status == "ERROR":
        print(f"{C_RED}[❌] Gagal login: {data}{C_RESET}")
        if not setup_cookie(): return
        session = load_session()
        status, data = get_balance(session)
        if status != "SUKSES":
            print(f"{C_RED}[❌] Masih gagal login: {data}{C_RESET}")
            return
            
    elif status == "CAPTCHA":
        print(f"{C_RED}[❌] {data}{C_RESET}")
        return

    print(f"{C_GREEN}[✓] Login Sukses!{C_RESET}")
    print(f"    ├─ 💰 Saldo : {C_YELLOW}{data.get('balance')}{C_RESET}")
    print(f"    └─ 🪙 Koin  : {C_YELLOW}{data.get('coins')}{C_RESET}")

    loop = 1
    while True:
        print(f"\n{C_CYAN}--------------------------------------------------{C_RESET}")
        print(f"{C_BOLD} [ TUGAS KE-{loop} ]{C_RESET}")
        print(f"{C_CYAN}--------------------------------------------------{C_RESET}")
        
        status = process_task(session, current_ip)
        
        if status == "SUKSES":
            loop += 1
            # Cek saldo hanya tiap 5 tugas untuk hemat request
            if loop % 5 == 0:
                s_bal, new_data = get_balance(session)
                if s_bal == "SUKSES":
                    print(f"{C_GREEN}[💰] Saldo Terbaru: {new_data.get('balance')} | Koin: {new_data.get('coins')}{C_RESET}")
            if loop % 10 == 0:
                try:
                    check_and_update()
                except Exception:
                    pass

            jeda = random.randint(30, 55) # Jeda cepat (level fast)
            print(f"{C_YELLOW}⏳ Jeda Anti-Banned ({jeda} detik)...{C_RESET}")
            time.sleep(jeda)
            
        elif status == "CAPTCHA":
            wait_cap = 45
            print(f"\n{C_YELLOW}⏳ CAPTCHA belum selesai. Coba lagi dalam {wait_cap} detik...{C_RESET}")
            time.sleep(wait_cap)
            continue
        elif status == "AUTH_ERROR":
            print(f"\n{C_RED}{C_BOLD}[!] SESI MATI / COOKIE KEDALUWARSA!{C_RESET}")
            if not setup_cookie(): break
            session = load_session()
            continue
            
        elif status == "LIMIT":
            jeda = 300
            print(f"{C_YELLOW}⏳ Batas harian/jeda tercapai. Menunggu {jeda//60} menit...{C_RESET}")
            time.sleep(jeda)
            
        elif status == "RETRY":
            print(f"{C_CYAN}[i] Retry start task setelah pending CAPTCHA...{C_RESET}")
            time.sleep(3)
            continue

        else:
            print(f"{C_YELLOW}[!] Error sementara. Coba lagi dalam 180 detik...{C_RESET}")
            time.sleep(180)
            s_bal, _ = get_balance(session)
            if s_bal == "AUTH_ERROR":
                print(f"{C_RED}[!] Sesi habis, perlu cookie baru.{C_RESET}")
                if not setup_cookie(): break
                session = load_session()
                continue
            continue

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{C_RED}Bot dihentikan oleh pengguna (CTRL+C).{C_RESET}")
        sys.exit(0)