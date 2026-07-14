"""Single-file Barcode Scanner Project
Python + OpenCV + NumPy + Pandas + Matplotlib + Tkinter + Flask + SQLite
Run: pip install -r requirements.txt && python app.py
Open: http://127.0.0.1:5000 | Desktop: python app.py --desktop
"""
from __future__ import annotations
import base64, csv, io, os, sqlite3, sys
from datetime import datetime
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request, send_file

try:
    import pandas as pd
except Exception:
    pd = None
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None
try:
    from pyzbar.pyzbar import decode as pyzbar_decode
except Exception:
    pyzbar_decode = None

APP_TITLE = "Barcode Scanner Mini Project"
BASE = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE, "barcode_scans.db")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# ----------------------------- SQLite Database -----------------------------
def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db() -> None:
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS scans(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code_type TEXT NOT NULL,
            data TEXT NOT NULL,
            source TEXT NOT NULL,
            confidence REAL DEFAULT 1,
            created_at TEXT NOT NULL)""")
        con.commit()

def save_scan(code_type: str, data: str, source: str, confidence: float = 1.0) -> None:
    if not data:
        return
    with db() as con:
        con.execute("INSERT INTO scans(code_type,data,source,confidence,created_at) VALUES(?,?,?,?,?)",
                    (code_type or "UNKNOWN", data, source, confidence, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        con.commit()

def history_rows(limit: int = 50) -> List[Dict[str, Any]]:
    with db() as con:
        rows = con.execute("SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]

# ----------------------------- Image Utilities -----------------------------
def file_to_img(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image. Upload JPG, PNG, WEBP, or BMP.")
    return img

def dataurl_to_img(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    return file_to_img(base64.b64decode(data_url))

def img_to_dataurl(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise ValueError("Image encode failed.")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

def resize(img: np.ndarray, max_w: int = 1200) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    return cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)

def variants(img: np.ndarray) -> List[np.ndarray]:
    img = resize(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    eq = cv2.equalizeHist(gray)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
    sharp = cv2.filter2D(img, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))
    return [img, gray, eq, th, sharp]

def points_list(points: Any) -> List[np.ndarray]:
    if points is None:
        return []
    arr = np.array(points, dtype=np.float32)
    if arr.size == 0:
        return []
    if arr.ndim == 2 and arr.shape[0] >= 4:
        return [arr.astype(int)]
    if arr.ndim == 3:
        return [p.astype(int) for p in arr if p.size >= 8]
    if arr.ndim == 4:
        return [p.reshape(-1, 2).astype(int) for p in arr if p.size >= 8]
    return []

def draw(img: np.ndarray, text: str, code_type: str, points: Any) -> np.ndarray:
    out = img.copy()
    polys = points_list(points)
    for poly in polys:
        cv2.polylines(out, [poly], True, (0, 255, 0), 3)
        x, y, w, h = cv2.boundingRect(poly)
        label = f"{code_type}: {text[:35]}"
        cv2.rectangle(out, (x, max(0, y - 30)), (x + min(680, len(label) * 12), y), (0, 255, 0), -1)
        cv2.putText(out, label, (x + 5, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 2)
    if not polys and text:
        cv2.putText(out, f"{code_type}: {text[:45]}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0), 2)
    return out

# ----------------------------- Barcode Scanner -----------------------------
def cv_barcode_detector() -> Any:
    if hasattr(cv2, "barcode_BarcodeDetector"):
        return cv2.barcode_BarcodeDetector()
    if hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"):
        return cv2.barcode.BarcodeDetector()
    return None

def scan_qr(img: np.ndarray) -> List[Dict[str, Any]]:
    found, det = [], cv2.QRCodeDetector()
    for v in variants(img):
        try:
            ok, infos, pts, _ = det.detectAndDecodeMulti(v)
            if ok:
                for i, data in enumerate(infos):
                    if data:
                        found.append({"type": "QR_CODE", "data": data, "points": pts[i] if pts is not None and len(pts) > i else None, "confidence": 1})
        except Exception:
            pass
        try:
            data, pts, _ = det.detectAndDecode(v)
            if data:
                found.append({"type": "QR_CODE", "data": data, "points": pts, "confidence": 1})
        except Exception:
            pass
    return found

def scan_opencv_barcode(img: np.ndarray) -> List[Dict[str, Any]]:
    det, found = cv_barcode_detector(), []
    if det is None:
        return found
    for v in variants(img):
        try:
            raw = det.detectAndDecode(v)
            infos, types, pts = [], [], None
            if isinstance(raw, tuple):
                if len(raw) == 4:
                    infos, types, pts = raw[1], raw[2], raw[3]
                elif len(raw) == 3:
                    infos, types, pts = raw
                elif len(raw) == 2:
                    infos, pts = raw
            if isinstance(infos, str):
                infos = [infos]
            if isinstance(types, str):
                types = [types]
            for i, data in enumerate(infos or []):
                if data:
                    p = np.array(pts)[i] if pts is not None and np.array(pts).ndim >= 3 and len(pts) > i else pts
                    found.append({"type": types[i] if i < len(types) else "BARCODE", "data": data, "points": p, "confidence": .95})
        except Exception:
            continue
    return found

def scan_pyzbar(img: np.ndarray) -> List[Dict[str, Any]]:
    found = []
    if pyzbar_decode is None:
        return found
    for v in variants(img):
        try:
            for item in pyzbar_decode(v):
                data = item.data.decode("utf-8", errors="replace")
                x, y, w, h = item.rect
                pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
                found.append({"type": item.type or "BARCODE", "data": data, "points": pts, "confidence": .99})
        except Exception:
            pass
    return found

def unique(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for it in items:
        key = (str(it.get("type")), str(it.get("data")))
        if it.get("data") and key not in seen:
            seen.add(key); out.append(it)
    return out

def scan_image(img: np.ndarray, source: str, save: bool = True) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    img = resize(img)
    results = unique(scan_qr(img) + scan_opencv_barcode(img) + scan_pyzbar(img))
    annotated = img.copy()
    for r in results:
        annotated = draw(annotated, r["data"], r["type"], r.get("points"))
        if save:
            save_scan(r["type"], r["data"], source, float(r.get("confidence", 1)))
    if not results:
        cv2.putText(annotated, "No barcode found - use clear image and good light", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
    clean = [{"type": r["type"], "data": r["data"], "confidence": round(float(r.get("confidence", 1)), 2)} for r in results]
    return clean, annotated

# ----------------------------- HTML/CSS/JS Frontend -----------------------------
HTML = r'''
<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{title}}</title><style>
*{box-sizing:border-box}body{margin:0;font-family:Arial,sans-serif;color:#eef;background:radial-gradient(circle at top,#273b76,#090d18 60%,#03050b);min-height:100vh}header{text-align:center;padding:28px 14px}h1{margin:0;font-size:34px}p{color:#b9c4d6}.wrap{max-width:1150px;margin:auto;padding:0 16px 35px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.card{background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.14);border-radius:18px;padding:18px;box-shadow:0 18px 45px rgba(0,0,0,.25)}button,.btn,label{border:0;border-radius:12px;padding:11px 16px;color:white;background:linear-gradient(135deg,#3b82f6,#06b6d4);cursor:pointer;font-weight:700;text-decoration:none;display:inline-block}.sec{background:rgba(255,255,255,.14)}.danger{background:linear-gradient(135deg,#ef4444,#f97316)}input{display:none}video,img{width:100%;border-radius:14px;background:#070a12;border:1px solid rgba(255,255,255,.15)}img{margin-top:12px;max-height:430px;object-fit:contain}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.status{margin-top:12px;padding:12px;border-radius:12px;background:rgba(0,0,0,.25);color:#dbe5f5}.item{margin:10px 0;padding:12px;border-radius:12px;background:rgba(34,197,94,.15);border:1px solid rgba(34,197,94,.35);word-break:break-word}.item b{color:#8ef3b0}table{width:100%;border-collapse:collapse;margin-top:12px}th,td{padding:10px;text-align:left;border-bottom:1px solid rgba(255,255,255,.1);font-size:14px}th{color:#9bd5ff;background:rgba(255,255,255,.08)}.pill{padding:5px 9px;border-radius:999px;background:rgba(96,165,250,.22)}@media(max-width:850px){.grid{grid-template-columns:1fr}h1{font-size:27px}}
</style></head><body><header><h1>📦 Barcode Scanner Mini Project</h1><p>Python + OpenCV + NumPy + Flask + SQLite + HTML/CSS/JavaScript</p></header><div class="wrap">
<div class="grid"><section class="card"><h2>1) Upload Image</h2><div class="row"><label for="file">Choose Image</label><input id="file" type="file" accept="image/*"><button onclick="uploadImg()">Scan Upload</button><button class="sec" onclick="resetAll()">Reset</button></div><img id="preview" style="display:none"><div id="upStatus" class="status">Select barcode/QR image.</div></section>
<section class="card"><h2>2) Camera Scanner</h2><video id="video" autoplay playsinline muted></video><canvas id="canvas" style="display:none"></canvas><div class="row" style="margin-top:12px"><button onclick="startCam()">Start Camera</button><button id="scanBtn" onclick="scanFrame()" disabled>Scan Frame</button><button class="sec" onclick="stopCam()">Stop</button></div><div id="camStatus" class="status">Camera not started.</div></section></div>
<section class="card" style="margin-top:18px"><h2>Scan Results</h2><div id="results" class="status">No result yet.</div></section>
<section class="card" style="margin-top:18px"><div class="row" style="justify-content:space-between"><h2>SQLite History</h2><div class="row"><a class="btn sec" href="/export_csv">Download CSV</a><a class="btn sec" href="/report.png" target="_blank">View Chart</a><button class="danger" onclick="clearHis()">Clear</button></div></div><div id="history"></div></section></div>
<script>
let f=null,stream=null;const file=document.getElementById('file'),preview=document.getElementById('preview'),results=document.getElementById('results');
file.onchange=()=>{f=file.files[0];if(f){preview.src=URL.createObjectURL(f);preview.style.display='block';upStatus.textContent='Selected: '+f.name}};
function esc(t){return String(t).replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]))}
function show(p){results.innerHTML=(!p.results||!p.results.length)?'No barcode/QR detected. Try clear image.':p.results.map(r=>`<div class="item"><b>${esc(r.type)}</b><br>Data: ${esc(r.data)}<br>Confidence: ${r.confidence}</div>`).join('');if(p.image){preview.src=p.image;preview.style.display='block'}loadHis()}
async function uploadImg(){if(!f){alert('Choose image first');return}let form=new FormData();form.append('image',f);upStatus.textContent='Scanning...';let r=await fetch('/scan_upload',{method:'POST',body:form});let p=await r.json();upStatus.textContent=r.ok?'Scan complete':(p.error||'Error');if(r.ok)show(p)}
async function startCam(){try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'},audio:false});video.srcObject=stream;scanBtn.disabled=false;camStatus.textContent='Camera started. Keep barcode in frame.'}catch(e){camStatus.textContent='Camera error: '+e.message}}
function stopCam(){if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;scanBtn.disabled=true;camStatus.textContent='Camera stopped'}
async function scanFrame(){canvas.width=video.videoWidth;canvas.height=video.videoHeight;canvas.getContext('2d').drawImage(video,0,0);camStatus.textContent='Scanning frame...';let r=await fetch('/scan_frame',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:canvas.toDataURL('image/jpeg',.9)})});show(await r.json());camStatus.textContent='Frame scan complete'}
function resetAll(){f=null;file.value='';preview.style.display='none';results.innerHTML='No result yet.';upStatus.textContent='Select barcode/QR image.'}
async function loadHis(){let rows=await (await fetch('/history')).json();history.innerHTML=!rows.length?'<div class="status">No history yet.</div>':`<table><tr><th>ID</th><th>Type</th><th>Data</th><th>Source</th><th>Time</th></tr>${rows.map(r=>`<tr><td>${r.id}</td><td><span class="pill">${esc(r.code_type)}</span></td><td>${esc(r.data)}</td><td>${esc(r.source)}</td><td>${esc(r.created_at)}</td></tr>`).join('')}</table>`}
async function clearHis(){if(confirm('Clear history?')){await fetch('/clear_history',{method:'POST'});loadHis()}}loadHis();
</script></body></html>
'''

# ----------------------------- Flask Routes -----------------------------
@app.route("/")
def home():
    return render_template_string(HTML, title=APP_TITLE)

@app.route("/scan_upload", methods=["POST"])
def scan_upload():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400
        results, annotated = scan_image(file_to_img(request.files["image"].read()), "upload", True)
        return jsonify({"results": results, "image": img_to_dataurl(annotated)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/scan_frame", methods=["POST"])
def scan_frame():
    try:
        results, annotated = scan_image(dataurl_to_img(request.json.get("image", "")), "camera", True)
        return jsonify({"results": results, "image": img_to_dataurl(annotated)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/history")
def history():
    return jsonify(history_rows(50))

@app.route("/clear_history", methods=["POST"])
def clear_history():
    with db() as con:
        con.execute("DELETE FROM scans"); con.commit()
    return jsonify({"status": "cleared"})

@app.route("/export_csv")
def export_csv():
    rows = history_rows(10000)
    if pd is not None:
        data = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
    else:
        s = io.StringIO(); w = csv.DictWriter(s, fieldnames=["id", "code_type", "data", "source", "confidence", "created_at"])
        w.writeheader(); w.writerows(rows); data = s.getvalue().encode("utf-8")
    return send_file(io.BytesIO(data), mimetype="text/csv", as_attachment=True, download_name="barcode_scan_history.csv")

@app.route("/report.png")
def report_png():
    if plt is None:
        return jsonify({"error": "Matplotlib not installed"}), 500
    counts: Dict[str, int] = {}
    for r in history_rows(10000):
        counts[r["code_type"]] = counts.get(r["code_type"], 0) + 1
    if not counts:
        counts = {"No Data": 0}
    fig = plt.figure(figsize=(8, 4.5)); ax = fig.add_subplot(111)
    ax.bar(list(counts.keys()), list(counts.values()))
    ax.set_title("Barcode / QR Scan Count by Type"); ax.set_xlabel("Code Type"); ax.set_ylabel("Total Scans")
    ax.tick_params(axis="x", rotation=20); fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150); plt.close(fig); buf.seek(0)
    return send_file(buf, mimetype="image/png")

@app.route("/health")
def health():
    return jsonify({"opencv": cv2.__version__, "numpy": np.__version__, "pandas": pd is not None,
                    "matplotlib": plt is not None, "opencv_barcode": cv_barcode_detector() is not None,
                    "pyzbar_optional": pyzbar_decode is not None, "database": DB_PATH})

# ----------------------------- Optional Tkinter GUI -----------------------------
def desktop() -> None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except Exception as e:
        print("Tkinter unavailable:", e); return
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(title="Select barcode image", filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All", "*.*")])
    if not path:
        return
    img = cv2.imread(path)
    if img is None:
        messagebox.showerror("Error", "Image open failed"); return
    res, ann = scan_image(img, "desktop", True)
    messagebox.showinfo("Result", "\n".join([f"{r['type']}: {r['data']}" for r in res]) if res else "No barcode found")
    cv2.imshow("Barcode Scanner Result", ann); cv2.waitKey(0); cv2.destroyAllWindows()

# ----------------------------- Main -----------------------------
def main() -> None:
    init_db()
    if len(sys.argv) > 1 and sys.argv[1].lower() in {"--desktop", "desktop", "gui"}:
        desktop(); return
    print("\nBarcode Scanner running: http://127.0.0.1:5000")
    print("Health: http://127.0.0.1:5000/health\n")
    app.run(host="127.0.0.1", port=5000, debug=True)

if __name__ == "__main__":
    main()
