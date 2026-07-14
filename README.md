# Barcode Scanner Mini Project - Single Code File

This project uses one main code file: `app.py`.

## Features
- Python Flask web app
- HTML, CSS, JavaScript embedded in `app.py`
- OpenCV + NumPy barcode/QR scanning
- SQLite database scan history
- Pandas CSV export
- Matplotlib chart report
- Optional Tkinter desktop image scanner
- Easy VS Code run commands

## Run in VS Code Windows
```powershell
cd barcode_scanner_one_code
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open browser:
```text
http://127.0.0.1:5000
```

## Desktop GUI mode
```powershell
python app.py --desktop
```

## Important note
For easiest setup, this project uses `opencv-contrib-python` because OpenCV barcode module is included there.
`pyzbar` is optional fallback. If pyzbar gives ZBar issue on Windows, the app can still run with OpenCV QR/barcode support.
