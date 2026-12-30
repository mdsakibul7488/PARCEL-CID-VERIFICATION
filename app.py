#!/usr/bin/env python3
"""Parcel Evidence: WhatsApp video folder + pasted IDs -> Drive + Sheet."""
from __future__ import annotations

import json
import os
import re
import threading
import traceback
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import (
    BOTH,
    END,
    LEFT,
    RIGHT,
    StringVar,
    Tk,
    filedialog,
    messagebox,
    ttk,
)
import tkinter as tk

import cv2
import numpy as np
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

try:
    import zxingcpp
except Exception:  # pragma: no cover
    zxingcpp = None

APP_DIR = Path(__file__).resolve().parent
CREDENTIALS_FILE = APP_DIR / "credentials.json"
TOKEN_FILE = APP_DIR / ""
CONFIG_FILE = APP_DIR / "config.json"

SCOPES = [
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/spreadsheets",
]

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".webm", ".m4v"}
PAT_RE = re.compile(r"[A-Z]{2}\d{6}[A-Z0-9]{6}")
FRAME_TIMES_SEC = (0.15, 0.4, 0.8, 1.2, 1.8, 2.4, 3.0, 3.6, 4.2)
ROOT_FOLDER_NAME = "ParcelEvidence"
SHEET_TITLE = "Parcel Evidence"
SHEET_TAB = "Evidence"
HEADERS = [
    "Batch ID",
    "Date",
    "Parcel ID",
    "Video",
    "Status",
    "Original File",
    "Size MB",
    "Processed At",
    "Notes",
    "Drive File ID",
]
MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".3gp": "video/3gpp",
    ".webm": "video/webm",
    ".m4v": "video/mp4",
}


def load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "spreadsheet_id": "",
        "drive_root_folder_id": "",
        "share_mode": "domain",
    }


def save_config(cfg: dict) -> None:
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def sanitize_batch_id(raw: str) -> str:
    s = (raw or "").strip()
    s = re.sub(r'[\\/:*?"<>|]+', "_", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:120]


def drive_quote(name: str) -> str:
    return name.replace("\\", "\\\\").replace("'", "\\'")


def parse_id_text(text: str) -> tuple[list[str], list[str], int]:
    """Returns (unique_valid_ids, invalid_lines, duplicate_count)."""
    valid: list[str] = []
    invalid: list[str] = []
    seen: set[str] = set()
    dupes = 0
    for line in (text or "").splitlines():
        raw = line.strip().strip('"').strip("'").strip()
        if not raw:
            continue
        parts = re.split(r"[\t,;]+", raw)
        token = parts[0].strip().strip('"').strip("'")
        cleaned = re.sub(r"[^A-Za-z0-9]", "", token).upper()
        if PAT_RE.fullmatch(cleaned):
            if cleaned in seen:
                dupes += 1
                continue
            seen.add(cleaned)
            valid.append(cleaned)
        else:
            invalid.append(raw[:80])
    return valid, invalid, dupes


def extract_pats(raw_texts: list[str]) -> list[str]:
    found: list[str] = []
    for raw in raw_texts:
        cleaned = re.sub(r"[^A-Za-z0-9]", "", raw or "").upper()
        for m in PAT_RE.finditer(cleaned):
            found.append(m.group())
    return list(dict.fromkeys(found))


def preprocess_variants(frame_bgr: np.ndarray) -> list[np.ndarray]:
    variants = [frame_bgr]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    variants.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(cv2.cvtColor(thr, cv2.COLOR_GRAY2BGR))
    variants.append(cv2.cvtColor(255 - thr, cv2.COLOR_GRAY2BGR))
    h, w = frame_bgr.shape[:2]
    if max(h, w) < 1400:
        scaled = cv2.resize(
            frame_bgr,
            (int(w * 1.8), int(h * 1.8)),
            interpolation=cv2.INTER_CUBIC,
        )
        variants.append(scaled)
    return variants


def decode_zxing(frame_bgr: np.ndarray) -> list[str]:
    if zxingcpp is None:
        return []
    texts: list[str] = []
    for img in preprocess_variants(frame_bgr):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        try:
            for code in zxingcpp.read_barcodes(rgb):
                if getattr(code, "text", None):
                    texts.append(code.text)
        except Exception:
            continue
        if extract_pats(texts):
            break
    return texts


def decode_cv2_qr(frame_bgr: np.ndarray) -> list[str]:
    texts: list[str] = []
    det = cv2.QRCodeDetector()
    try:
        data, _, _ = det.detectAndDecode(frame_bgr)
        if data:
            texts.append(data)
    except Exception:
        pass
    try:
        ok, decoded, _, _ = det.detectAndDecodeMulti(frame_bgr)
        if ok and decoded is not None:
            texts.extend([d for d in decoded if d])
    except Exception:
        pass
    return texts


def read_pats_from_video(path: Path) -> tuple[list[str], str]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], "Failed: video open"

    texts: list[str] = []
    try:
        for t in FRAME_TIMES_SEC:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            texts.extend(decode_zxing(frame))
            texts.extend(decode_cv2_qr(frame))
            pats = extract_pats(texts)
            if len(pats) == 1:
                return pats, "ok"
        return extract_pats(texts), "ok"
    finally:
        cap.release()


def google_creds():
    if not CREDENTIALS_FILE.exists():
        raise FileNotFoundError(
            f"credentials.json নেই। Google Cloud থেকে ডাউনলোড করে রাখো:\n{CREDENTIALS_FILE}"
        )
    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_FILE), SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    return creds


def ensure_drive_folder(drive, name: str, parent_id: str | None = None) -> str:
    q = (
        f"name = '{drive_quote(name)}' and mimeType = 'application/vnd.google-apps.folder' "
        f"and trashed = false"
    )
    if parent_id:
        q += f" and '{parent_id}' in parents"
    res = drive.files().list(q=q, spaces="drive", fields="files(id, name)", pageSize=10).execute()
    files = res.get("files", [])
    if files:
        return files[0]["id"]
    meta: dict = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
    if parent_id:
        meta["parents"] = [parent_id]
    folder = drive.files().create(body=meta, fields="id").execute()
    return folder["id"]


def apply_share(drive, file_id: str, mode: str, domain: str | None) -> None:
    if mode == "none" or not file_id:
        return
    try:
        if mode == "domain" and domain:
            drive.permissions().create(
                fileId=file_id,
                body={"type": "domain", "role": "reader", "domain": domain},
                fields="id",
            ).execute()
        elif mode == "anyone":
            drive.permissions().create(
                fileId=file_id,
                body={"type": "anyone", "role": "reader", "allowFileDiscovery": False},
                fields="id",
            ).execute()
    except Exception:
        if mode != "anyone":
            try:
                drive.permissions().create(
                    fileId=file_id,
                    body={"type": "anyone", "role": "reader", "allowFileDiscovery": False},
                    fields="id",
                ).execute()
            except Exception:
                pass


def upload_video(
    drive, local: Path, name: str, folder_id: str, share_mode: str, domain: str | None
) -> dict:
    mime = MIME_BY_EXT.get(local.suffix.lower(), "video/mp4")
    media = MediaFileUpload(str(local), mimetype=mime, resumable=True)
    meta = {"name": name, "parents": [folder_id]}
    f = (
        drive.files()
        .create(body=meta, media_body=media, fields="id, name, webViewLink, size")
        .execute()
    )
    apply_share(drive, f["id"], share_mode, domain)
    return drive.files().get(fileId=f["id"], fields="id, name, webViewLink, size").execute()


def rename_drive_file(drive, file_id: str, new_name: str) -> dict:
    return (
        drive.files()
        .update(fileId=file_id, body={"name": new_name}, fields="id, name, webViewLink")
        .execute()
    )


def hyperlink(url: str) -> str:
    if not url:
        return ""
    safe = url.replace('"', '""')
    return f'=HYPERLINK("{safe}","▶ Video")'


def list_videos(folder: Path) -> list[Path]:
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT],
        key=lambda p: p.name.lower(),
    )


def sheet_init(sheets, spreadsheet_id: str) -> None:
    meta = sheets.spreadsheets().get(spreadsheetId=spreadsheet_id).execute()
    first = meta["sheets"][0]
    sheet_id = first["properties"]["sheetId"]
    title = first["properties"]["title"]
    if title != SHEET_TAB:
        sheets.spreadsheets().batchUpdate(
            spreadsheetId=spreadsheet_id,
            body={
                "requests": [
                    {
                        "updateSheetProperties": {
                            "properties": {"sheetId": sheet_id, "title": SHEET_TAB},
                            "fields": "title",
                        }
                    }
                ]
            },
        ).execute()
    data = (
        sheets.spreadsheets()
        .values()
        .get(spreadsheetId=spreadsheet_id, range=f"{SHEET_TAB}!A1:J1")
        .execute()
        .get("values", [])
    )
    if not data:
        sheets.spreadsheets().values().update(
            spreadsheetId=spreadsheet_id,
            range=f"{SHEET_TAB}!A1",
            valueInputOption="RAW",
            body={"values": [HEADERS]},
        ).execute()
        sheets.spreadsheets().batchUpdate(
            spreadsheetId=spreadsheet_id,
            body={
                "requests": [
                    {
                        "updateSheetProperties": {
                            "properties": {
                                "sheetId": sheet_id,
                                "gridProperties": {"frozenRowCount": 1},
                            },
                            "fields": "gridProperties.frozenRowCount",
                        }
                    }
                ]
            },
        ).execute()


def sheet_append_rows(sheets, spreadsheet_id: str, rows: list[list]) -> int:
    """Append rows; return 1-based starting row number."""
    if not rows:
        return 0
    res = (
        sheets.spreadsheets()
        .values()
        .append(
            spreadsheetId=spreadsheet_id,
            range=f"{SHEET_TAB}!A:J",
            valueInputOption="USER_ENTERED",
            insertDataOption="INSERT_ROWS",
            body={"values": rows},
        )
        .execute()
    )
    updated = res["updates"]["updatedRange"]
    m = re.search(r"!A(\d+)", updated)
    return int(m.group(1)) if m else 0


def sheet_update_row(sheets, spreadsheet_id: str, row_num: int, row: list) -> None:
    sheets.spreadsheets().values().update(
        spreadsheetId=spreadsheet_id,
        range=f"{SHEET_TAB}!A{row_num}:J{row_num}",
        valueInputOption="USER_ENTERED",
        body={"values": [row]},
    ).execute()


def classify(pats: list[str], err: str, id_set: set[str]) -> tuple[str, str, str]:
    """status, pat, note"""
    if err.startswith("Failed"):
        return "Failed", "", err
    if len(pats) == 1 and pats[0] in id_set:
        return "Ready", pats[0], "Auto"
    if len(pats) == 1 and pats[0] not in id_set:
        return "Needs review", pats[0], "ID not in list"
    if len(pats) > 1:
        return "Needs review", "", "Multiple IDs: " + ", ".join(pats)
    return "Needs review", "", "No barcode/QR"


class App:
    def __init__(self, root: Tk):
        self.root = root
        root.title("Parcel Evidence Processor")
        root.geometry("1040x740")
        root.minsize(900, 600)

        self.batch_var = StringVar()
        self.folder_var = StringVar()
        self.status_var = StringVar(value="Google কানেক্ট করো, তারপর Batch ID + folder + IDs দাও।")
        self.pat_var = StringVar()
        self.counts_var = StringVar(value="Videos: 0   IDs: 0")
        self.busy = False
        self.rows_data: dict[str, dict] = {}
        self.name_counts: dict[str, int] = {}
        self.cfg = load_config()
        self.drive = None
        self.sheets = None
        self.domain = None
        self.user_email = ""

        pad = ttk.Frame(root, padding=8)
        pad.pack(fill="x")

        r1 = ttk.Frame(pad)
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="Batch ID:", width=14).pack(side=LEFT)
        ttk.Entry(r1, textvariable=self.batch_var, width=50).pack(side=LEFT, fill="x", expand=True)
        ttk.Label(r1, text="(খালি থাকলে Process হবে না)").pack(side=LEFT, padx=8)

        r2 = ttk.Frame(pad)
        r2.pack(fill="x", pady=2)
        ttk.Label(r2, text="Video folder:", width=14).pack(side=LEFT)
        ttk.Entry(r2, textvariable=self.folder_var).pack(side=LEFT, fill="x", expand=True, padx=(0, 6))
        ttk.Button(r2, text="Browse", command=self.browse).pack(side=LEFT)

        body = ttk.Frame(root, padding=(8, 0, 8, 0))
        body.pack(fill=BOTH, expand=True)

        left = ttk.Frame(body)
        left.pack(side=LEFT, fill=BOTH, expand=True)
        ttk.Label(left, text="Parcel IDs — Excel/Sheet থেকে পেস্ট (এক লাইনে একটি):").pack(anchor="w")
        self.id_text = tk.Text(left, height=10, wrap="none")
        self.id_text.pack(fill=BOTH, expand=True, pady=4)
        self.id_text.bind("<KeyRelease>", lambda _e: self.refresh_counts())

        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=4)
        ttk.Button(btns, text="Load CSV (optional)", command=self.load_csv).pack(side=LEFT)
        ttk.Button(btns, text="Process", command=self.start).pack(side=LEFT, padx=8)
        ttk.Label(btns, textvariable=self.counts_var).pack(side=LEFT, padx=8)

        self.progress = ttk.Progressbar(root, mode="determinate")
        self.progress.pack(fill="x", padx=8, pady=4)
        ttk.Label(root, textvariable=self.status_var).pack(anchor="w", padx=8)

        cols = ("status", "pat", "file", "note")
        self.tree = ttk.Treeview(root, columns=cols, show="headings", height=12)
        self.tree.heading("status", text="Status")
        self.tree.heading("pat", text="Parcel ID")
        self.tree.heading("file", text="Original file")
        self.tree.heading("note", text="Notes")
        self.tree.column("status", width=130)
        self.tree.column("pat", width=180)
        self.tree.column("file", width=280)
        self.tree.column("note", width=360)
        self.tree.tag_configure("Ready", background="#e8f8ee")
        self.tree.tag_configure("Needs review", background="#fff4d6")
        self.tree.tag_configure("No video", background="#f0f0f0")
        self.tree.tag_configure("Failed", background="#ffe0e0")
        self.tree.tag_configure("Resolved", background="#e8eef8")
        self.tree.pack(fill=BOTH, expand=True, padx=8, pady=4)
        self.tree.bind("<<TreeviewSelect>>", self.on_select)

        rev = ttk.Frame(root, padding=8)
        rev.pack(fill="x")
        ttk.Label(rev, text="Needs review → Parcel ID:").pack(side=LEFT)
        ttk.Entry(rev, textvariable=self.pat_var, width=24).pack(side=LEFT, padx=6)
        ttk.Button(rev, text="Apply PAT", command=self.apply_pat).pack(side=LEFT)
        ttk.Button(rev, text="Open Sheet", command=self.open_sheet).pack(side=RIGHT, padx=4)
        ttk.Button(rev, text="Connect Google", command=lambda: self.connect(False)).pack(side=RIGHT)

        self.logbox = tk.Text(root, height=7)
        self.logbox.pack(fill="x", padx=8, pady=(0, 8))

        self.connect(silent=True)
        self.refresh_counts()

    def log_msg(self, msg: str) -> None:
        def _():
            self.logbox.insert(END, msg + "\n")
            self.logbox.see(END)
            self.status_var.set(msg[:160])

        self.root.after(0, _)

    def refresh_counts(self) -> None:
        folder = Path(self.folder_var.get().strip())
        nvid = len(list_videos(folder)) if folder.is_dir() else 0
        ids, _, _ = parse_id_text(self.id_text.get("1.0", END))
        self.counts_var.set(f"Videos: {nvid}   IDs: {len(ids)}")

    def browse(self) -> None:
        d = filedialog.askdirectory()
        if d:
            self.folder_var.set(d)
            self.refresh_counts()

    def load_csv(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[("CSV / text", "*.csv *.txt"), ("All", "*.*")]
        )
        if not path:
            return
        try:
            raw = Path(path).read_text(encoding="utf-8-sig")
        except Exception:
            raw = Path(path).read_text(encoding="utf-16")
        ids, invalid, _ = parse_id_text(raw)
        self.id_text.delete("1.0", END)
        self.id_text.insert("1.0", "\n".join(ids))
        self.refresh_counts()
        extra = f"  (skip {len(invalid)})" if invalid else ""
        self.log_msg(f"CSV থেকে {len(ids)} ID লোড{extra}")

    def connect(self, silent: bool = False) -> None:
        try:
            creds = google_creds()
            self.drive = build("drive", "v3", credentials=creds)
            self.sheets = build("sheets", "v4", credentials=creds)
            try:
                about = self.drive.about().get(fields="user").execute()
                self.user_email = about["user"]["emailAddress"]
            except Exception:
                self.user_email = ""
            self.domain = self.user_email.split("@")[-1] if "@" in self.user_email else None
            self.ensure_backend()
            self.log_msg(f"Connected: {self.user_email or 'Google OK'}")
        except Exception as e:
            self.log_msg(f"Google connect error: {e}")
            if not silent:
                messagebox.showerror("Google", str(e))

    def ensure_backend(self) -> None:
        cfg = load_config()
        if not cfg.get("drive_root_folder_id"):
            cfg["drive_root_folder_id"] = ensure_drive_folder(self.drive, ROOT_FOLDER_NAME)
        if not cfg.get("spreadsheet_id"):
            ss = (
                self.sheets.spreadsheets()
                .create(
                    body={
                        "properties": {"title": SHEET_TITLE},
                        "sheets": [{"properties": {"title": SHEET_TAB}}],
                    }
                )
                .execute()
            )
            sid = ss["spreadsheetId"]
            try:
                prev = (
                    self.drive.files()
                    .get(fileId=sid, fields="parents")
                    .execute()
                    .get("parents", [])
                )
                self.drive.files().update(
                    fileId=sid,
                    addParents=cfg["drive_root_folder_id"],
                    removeParents=",".join(prev) if prev else None,
                    fields="id, parents",
                ).execute()
            except Exception:
                pass
            cfg["spreadsheet_id"] = sid
        save_config(cfg)
        self.cfg = cfg
        try:
            sheet_init(self.sheets, cfg["spreadsheet_id"])
        except Exception:
            cfg["spreadsheet_id"] = ""
            save_config(cfg)
            raise
        apply_share(
            self.drive,
            cfg["drive_root_folder_id"],
            cfg.get("share_mode", "domain"),
            self.domain,
        )
        apply_share(
            self.drive,
            cfg["spreadsheet_id"],
            cfg.get("share_mode", "domain"),
            self.domain,
        )

    def start(self) -> None:
        if self.busy:
            return
        batch = sanitize_batch_id(self.batch_var.get())
        if not batch:
            messagebox.showwarning("Batch ID", "Batch ID লিখো। খালি রাখা যাবে না।")
            return
        self.batch_var.set(batch)
        folder = Path(self.folder_var.get().strip())
        if not folder.is_dir():
            messagebox.showwarning("Folder", "সঠিক ভিডিও ফোল্ডার সিলেক্ট করো।")
            return
        ids, invalid, dupes = parse_id_text(self.id_text.get("1.0", END))
        if not ids:
            messagebox.showwarning("IDs", "অন্তত একটা সঠিক Parcel ID পেস্ট করো।")
            return
        videos = list_videos(folder)
        msg = (
            f"Batch: {batch}\n"
            f"Videos: {len(videos)}\n"
            f"Valid IDs: {len(ids)}\n"
            f"Invalid lines skipped: {len(invalid)}\n"
            f"Duplicate IDs skipped: {dupes}\n\n"
            "Process শুরু?"
        )
        if invalid:
            msg += "\n\nInvalid example:\n" + "\n".join(invalid[:8])
        if not messagebox.askokcancel("Confirm", msg):
            return
        if not self.drive:
            self.connect()
            if not self.drive:
                return
        self.busy = True
        for i in self.tree.get_children():
            self.tree.delete(i)
        self.rows_data.clear()
        self.name_counts.clear()
        threading.Thread(
            target=self.process_folder,
            args=(folder, videos, ids, batch),
            daemon=True,
        ).start()

    def process_folder(self, folder: Path, videos: list[Path], ids: list[str], batch: str) -> None:
        try:
            id_set = set(ids)
            total = max(len(videos), 1)
            self.root.after(0, lambda: self.progress.configure(maximum=len(videos) + 1, value=0))
            day = datetime.now().strftime("%Y-%m-%d")
            share_mode = self.cfg.get("share_mode", "domain")
            batch_folder = ensure_drive_folder(
                self.drive, batch, self.cfg["drive_root_folder_id"]
            )
            apply_share(self.drive, batch_folder, share_mode, self.domain)

            pending: list[dict] = []
            matched: set[str] = set()

            for idx, path in enumerate(videos, start=1):
                self.log_msg(f"[{idx}/{len(videos)}] {path.name}")
                size_mb = round(path.stat().st_size / (1024 * 1024), 2)
                try:
                    pats, err = read_pats_from_video(path)
                    status, pat, note = classify(pats, err, id_set)

                    drive_id = ""
                    link = ""
                    if status != "Failed":
                        if status == "Ready":
                            matched.add(pat)
                            self.name_counts[pat] = self.name_counts.get(pat, 0) + 1
                            n = self.name_counts[pat]
                            drive_name = f"{pat}.mp4" if n == 1 else f"{pat}_{n}.mp4"
                            if n > 1:
                                note = f"Duplicate video {n}"
                        else:
                            drive_name = f"_REVIEW_{path.stem}{path.suffix}"
                        uploaded = upload_video(
                            self.drive, path, drive_name, batch_folder, share_mode, self.domain
                        )
                        drive_id = uploaded["id"]
                        link = uploaded.get("webViewLink", "")
                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    info = {
                        "batch": batch,
                        "date": day,
                        "pat": pat,
                        "status": status,
                        "orig": path.name,
                        "size": size_mb,
                        "processed": now,
                        "note": note,
                        "drive_id": drive_id,
                        "link": link,
                        "path": str(path),
                    }
                    pending.append(info)
                    self.root.after(0, lambda i=info: self.add_tree_row(i))
                except Exception:
                    self.log_msg(traceback.format_exc())
                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    info = {
                        "batch": batch,
                        "date": day,
                        "pat": "",
                        "status": "Failed",
                        "orig": path.name,
                        "size": size_mb,
                        "processed": now,
                        "note": "Unexpected error",
                        "drive_id": "",
                        "link": "",
                        "path": str(path),
                    }
                    pending.append(info)
                    self.root.after(0, lambda i=info: self.add_tree_row(i))
                self.root.after(0, lambda v=idx: self.progress.configure(value=v))

            for pid in ids:
                if pid in matched:
                    continue
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                info = {
                    "batch": batch,
                    "date": day,
                    "pat": pid,
                    "status": "No video",
                    "orig": "",
                    "size": "",
                    "processed": now,
                    "note": "Missing video",
                    "drive_id": "",
                    "link": "",
                    "path": "",
                }
                pending.append(info)
                self.root.after(0, lambda i=info: self.add_tree_row(i))

            self.log_msg("Sheet-এ লিখছি…")
            rows = [self.row_values(i) for i in pending]
            start = sheet_append_rows(self.sheets, self.cfg["spreadsheet_id"], rows)
            if start:
                for i, info in enumerate(pending):
                    info["sheet_row"] = start + i

            ready = sum(1 for i in pending if i["status"] == "Ready")
            review = sum(1 for i in pending if i["status"] == "Needs review")
            missing = sum(1 for i in pending if i["status"] == "No video")
            failed = sum(1 for i in pending if i["status"] == "Failed")
            self.log_msg(
                f"Done. Ready {ready} | Needs review {review} | No video {missing} | Failed {failed}"
            )
            self.root.after(0, lambda: self.progress.configure(value=len(videos) + 1))
        except Exception:
            self.log_msg(traceback.format_exc())
        finally:
            self.busy = False

    def row_values(self, info: dict) -> list:
        return [
            info.get("batch", ""),
            info.get("date", ""),
            info.get("pat", ""),
            hyperlink(info.get("link", "")),
            info.get("status", ""),
            info.get("orig", ""),
            info.get("size", ""),
            info.get("processed", ""),
            info.get("note", ""),
            info.get("drive_id", ""),
        ]

    def add_tree_row(self, info: dict) -> None:
        iid = self.tree.insert(
            "",
            END,
            values=(info["status"], info.get("pat", ""), info.get("orig", ""), info.get("note", "")),
            tags=(info["status"],),
        )
        self.rows_data[iid] = info

    def on_select(self, _e=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        info = self.rows_data.get(sel[0], {})
        if info.get("pat"):
            self.pat_var.set(info["pat"])

    def apply_pat(self) -> None:
        if self.busy:
            messagebox.showinfo("Busy", "Process শেষ হোক।")
            return
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Select", "একটা Needs review row সিলেক্ট করো।")
            return
        pat = re.sub(r"[^A-Za-z0-9]", "", self.pat_var.get()).upper()
        if not PAT_RE.fullmatch(pat):
            messagebox.showwarning(
                "PAT",
                "ফরম্যাট: ২ অক্ষর + ৬ সংখ্যা + ৬ মিক্স\nউদাহরণ: BA250322K7M2N9",
            )
            return
        iid = sel[0]
        info = self.rows_data.get(iid)
        if not info:
            return
        if info.get("status") == "No video":
            messagebox.showinfo("Row", "এটা No video সারি। ভিডিওওয়ালা row সিলেক্ট করো।")
            return
        if not info.get("drive_id"):
            messagebox.showwarning("Drive", "এই ফাইল Drive-এ নেই।")
            return
        try:
            self.name_counts[pat] = self.name_counts.get(pat, 0) + 1
            n = self.name_counts[pat]
            new_name = f"{pat}.mp4" if n == 1 else f"{pat}_{n}.mp4"
            renamed = rename_drive_file(self.drive, info["drive_id"], new_name)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            info["pat"] = pat
            info["status"] = "Ready"
            info["note"] = "Manual PAT"
            info["processed"] = now
            info["link"] = renamed.get("webViewLink") or info.get("link", "")
            if info.get("sheet_row"):
                sheet_update_row(
                    self.sheets, self.cfg["spreadsheet_id"], info["sheet_row"], self.row_values(info)
                )
            self.tree.item(
                iid,
                values=("Ready", pat, info.get("orig", ""), "Manual PAT"),
                tags=("Ready",),
            )
            # same-batch No video row for this ID → Resolved
            for other_iid, other in list(self.rows_data.items()):
                if (
                    other is not info
                    and other.get("status") == "No video"
                    and other.get("pat") == pat
                    and other.get("batch") == info.get("batch")
                ):
                    other["status"] = "Resolved"
                    other["note"] = "Resolved: video assigned manually"
                    other["processed"] = now
                    if other.get("sheet_row"):
                        sheet_update_row(
                            self.sheets,
                            self.cfg["spreadsheet_id"],
                            other["sheet_row"],
                            self.row_values(other),
                        )
                    self.tree.item(
                        other_iid,
                        values=("Resolved", pat, "", other["note"]),
                        tags=("Resolved",),
                    )
            self.log_msg(f"Updated {info.get('orig')} → {new_name}")
        except Exception as e:
            messagebox.showerror("Update", str(e))

    def open_sheet(self) -> None:
        sid = self.cfg.get("spreadsheet_id")
        if not sid:
            messagebox.showinfo("Sheet", "আগে Connect Google করো।")
            return
        url = f"https://docs.google.com/spreadsheets/d/{sid}"
        try:
            os.startfile(url)
        except Exception:
            webbrowser.open(url)


if __name__ == "__main__":
    try:
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = Tk()
    try:
        root.option_add("*Font", ("Segoe UI", 10))
    except Exception:
        pass
    App(root)
    root.mainloop()