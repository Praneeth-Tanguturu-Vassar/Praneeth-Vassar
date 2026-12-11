#!/usr/bin/env python3
"""
generate_report.py
==================
Reads per-threshold classification JSON results and confusion matrix JSONs
from S3 for each district job and generates a formatted Excel report.

S3 structure it reads:
  {S3_PREFIX}/{district}/prediction/{crop}_{period}_output_{run_tag}/
    ensemble/threshold_{t}/
      {district}_{crop}_{period}_{thr_str}.json                    <- area (unsieved)
      {district}_{crop}_{period}_{thr_str}_sieved.json             <- area (sieved)
      {district}_{crop}_{period}_{thr_str}_confusion_matrix.json   <- CM (unsieved)
      {district}_{crop}_{period}_{thr_str}_sieved_confusion_matrix.json <- CM (sieved)

Output columns (Excel):
  District Name | Type of Classification | GT Mask Used | Run Time Period |
  Status | Probability Threshold |
  Prediction {crop} Area (in Ha) | Prediction {crop} Area Sieved (in Ha) |
  Department {crop} Declared Area (in Ha) |
  Accuracy | Precision | Recall | f1-score |           <- from unsieved confusion matrix
  Accuracy (Sieved) | Precision (Sieved) | Recall (Sieved) | f1-score (Sieved)  <- sieved CM

How to run:
  pip install openpyxl boto3
  python3 generate_report.py

Edit DISTRICT_JOBS, DEPT_DECLARED_AREA, THRESHOLDS, and OUTPUT_EXCEL
at the top of this file, then run.
"""

import json
import os
import sys
from pathlib import Path

import boto3
from botocore.client import Config as BotoCfg
from boto3.s3.transfer import TransferConfig

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
except ImportError:
    print("ERROR: openpyxl not installed.  pip install openpyxl")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════
# S3 CONFIG
# ══════════════════════════════════════════════════════════════════════

S3_ENDPOINT   = "https://s3.object.webwerksvmx.com"
S3_BUCKET     = "vaassarlabs"
S3_PREFIX     = "Embeddings_testing/Embeddings_12102026/District"
S3_ACCESS_KEY = os.environ.get("S3_ACCESS_KEY", "K-B1UOFELh9FPLDWWNxvv911xvZDwHEI")
S3_SECRET_KEY = os.environ.get("S3_SECRET_KEY", "fEYnYAMZywE7TQq6ePr6XEWimuf9l5Hj")

# ══════════════════════════════════════════════════════════════════════
# THRESHOLDS & OUTPUT
# ══════════════════════════════════════════════════════════════════════

THRESHOLDS   = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
OUTPUT_EXCEL = "classification_report.xlsx"

# ══════════════════════════════════════════════════════════════════════
# DEPARTMENT DECLARED AREA (Ha)
# Key: district name  →  declared area in hectares
# Leave as "" if unknown — cell will be blank in the report.
# ══════════════════════════════════════════════════════════════════════

DEPT_DECLARED_AREA = {
    "Solapur":    135900,
    "Akola":      225200,
    "Bid":        "",
    "Buldhana":   "",
    "Hingoli":    "",
    "Jalna":      "",
    "Latur":      "",
    "Nagpur":     "",
    "Nanded":     "",
    "Nandurbar":  "",
    "Ahmednagar": "",
    "Amravati":   "",
    "Parbhani":   "",
    "Satara":     "",
    "Yavatmal": "264400"
}

# ══════════════════════════════════════════════════════════════════════
# DISTRICT JOBS  — same format as run_pipeline.py
# ══════════════════════════════════════════════════════════════════════

DISTRICT_JOBS = [
    dict(
        # Embeddings
        district        = "Yavatmal",
        shp_path        = "/home/jovyan/data/deployment/MH_District_shape_files/Yavatmal.shp",
        district_column = "dtname",
        start_month     = "2025-07",
        n_months        = 5,
        # Classification
        mode            = "training",
        crop_name       = "Soybean",
        run_tag         = "Using_GT_2025_Final",
        gt_mask_tif     = "/home/jovyan/data/deployment/cropClassification/GT_Mask_Soybean_Crop/Yavatmal_Soybean_Balanced_GT_2025.tif",
    )
]

# ══════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════

_MONTH_ABBREV = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}
_MONTH_FULL = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May",     6: "June",     7: "July",   8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}


def compute_end_month(start_month: str, n_months: int) -> str:
    """Return the last month in the period (e.g. '2025-06' + 5 -> '2025-10')."""
    y, m  = (int(v) for v in start_month.split("-"))
    total = y * 12 + (m - 1) + (n_months - 1)
    return f"{total // 12}-{total % 12 + 1:02d}"


def period_display(start_month: str, end_month: str) -> str:
    """Human-readable period string.

    Same year  : 'June to Oct 2025'
    Cross year : 'Jul 2025 to Oct 2026'
    """
    sy, sm = (int(v) for v in start_month.split("-"))
    ey, em = (int(v) for v in end_month.split("-"))
    if sy == ey:
        return f"{_MONTH_FULL[sm]} to {_MONTH_ABBREV[em]} {ey}"
    return f"{_MONTH_ABBREV[sm]} {sy} to {_MONTH_ABBREV[em]} {ey}"


def thr_str(t: float) -> str:
    """Convert threshold float to underscore string (0.55 -> '0_55')."""
    return str(t).replace(".", "_")


def _thr_folder_prefix(district: str, crop: str, period_tag: str,
                        run_tag: str, threshold: float) -> str:
    """Return the S3 prefix for a threshold subfolder."""
    tag      = f"_{run_tag}" if run_tag else ""
    folder   = f"{crop}_{period_tag}_output{tag}"
    run_name = f"{district}_{crop}_{period_tag}"
    return (f"{S3_PREFIX}/{district}/prediction/{folder}"
            f"/ensemble/threshold_{threshold}/{run_name}_{thr_str(threshold)}")


def build_s3_area_key(district: str, crop: str, period_tag: str,
                      run_tag: str, threshold: float, sieved: bool) -> str:
    """Construct the S3 key for a threshold area JSON file."""
    base = _thr_folder_prefix(district, crop, period_tag, run_tag, threshold)
    return f"{base}{'_sieved' if sieved else ''}.json"


def build_s3_cm_key(district: str, crop: str, period_tag: str,
                    run_tag: str, threshold: float, sieved: bool) -> str:
    """Construct the S3 key for a confusion matrix JSON file."""
    base = _thr_folder_prefix(district, crop, period_tag, run_tag, threshold)
    return f"{base}{'_sieved' if sieved else ''}_confusion_matrix.json"


def _s3_client():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        config=BotoCfg(signature_version="s3v4"),
    )


def _fetch_json(s3_key: str, label: str) -> dict | None:
    """Download and parse a JSON file from S3. Returns None if missing."""
    s3 = _s3_client()
    try:
        obj = s3.get_object(Bucket=S3_BUCKET, Key=s3_key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except Exception as e:
        if "404" in str(e) or "NoSuchKey" in str(e):
            return None
        print(f"  [WARN] S3 error fetching {label}: {e}")
        return None


def fetch_area_from_s3(s3_key: str) -> dict | None:
    """Parse area JSON; returns {crop_area_ha, total_area_ha} or None."""
    data = _fetch_json(s3_key, "area JSON")
    if data is None:
        return None
    crop_area  = None
    total_area = data.get("total_ha")
    for cls in data.get("classes", []):
        if cls.get("class_value") == 2:
            crop_area = cls.get("area_ha")
            break
    if crop_area is None and total_area is None:
        return None
    return {"crop_area_ha": crop_area, "total_area_ha": total_area}


def fetch_cm_from_s3(s3_key: str) -> dict | None:
    """Parse confusion matrix JSON; returns {accuracy, precision, recall, f1_score} or None."""
    data = _fetch_json(s3_key, "confusion matrix JSON")
    if data is None:
        return None
    m = data.get("metrics", {})
    if not m:
        return None
    return {
        "accuracy":  m.get("accuracy"),
        "precision": m.get("precision"),
        "recall":    m.get("recall"),
        "f1_score":  m.get("f1_score"),
    }


# ══════════════════════════════════════════════════════════════════════
# DATA COLLECTION
# ══════════════════════════════════════════════════════════════════════

def collect_rows(jobs: list[dict], dept_declared_area: dict,
                 thresholds: list[float]) -> list[dict]:
    """Fetch S3 JSON data for every job × threshold combination.

    Returns a flat list of row dicts (one per threshold per job).
    """
    rows = []
    for job in jobs:
        district    = job["district"]
        crop        = job["crop_name"]
        start_month = job["start_month"]
        n_months    = job["n_months"]
        run_tag     = job.get("run_tag", "")
        end_month   = compute_end_month(start_month, n_months)
        period_tag  = f"{start_month}_{end_month}"
        period_disp = period_display(start_month, end_month)
        dept_area   = dept_declared_area.get(district, "")

        print(f"\n[{district}]  period={period_tag}  run_tag={run_tag}")

        # ── Fetch all thresholds first so we can set district-level status ──
        thr_results = []
        any_found   = False
        for t in thresholds:
            key_area     = build_s3_area_key(district, crop, period_tag, run_tag, t, False)
            key_area_s   = build_s3_area_key(district, crop, period_tag, run_tag, t, True)
            key_cm       = build_s3_cm_key(district, crop, period_tag, run_tag, t, False)
            key_cm_siev  = build_s3_cm_key(district, crop, period_tag, run_tag, t, True)

            print(f"  threshold={t} ...", end=" ", flush=True)
            area       = fetch_area_from_s3(key_area)
            area_siev  = fetch_area_from_s3(key_area_s)
            cm         = fetch_cm_from_s3(key_cm)
            cm_siev    = fetch_cm_from_s3(key_cm_siev)

            if area is not None or area_siev is not None:
                any_found = True
                print(f"crop={area['crop_area_ha'] if area else 'N/A'} Ha  "
                      f"sieved={area_siev['crop_area_ha'] if area_siev else 'N/A'} Ha  "
                      f"CM={'ok' if cm else 'N/A'}  CM_sieved={'ok' if cm_siev else 'N/A'}")
            else:
                print("Not Found")

            thr_results.append((t, area, area_siev, cm, cm_siev))

        # District-level status: same value for all threshold rows (merged cell)
        district_status = "Embeddings & Prediction Done" if any_found else "Not Found"
        if not any_found:
            print(f"  [WARN] No JSON files found for {district} — "
                  f"check S3 path and run_tag.")

        for t, area, area_siev, cm, cm_siev in thr_results:
            def _m(src, key):
                return src[key] if src else "Not Found"

            rows.append({
                "district":         district,
                "crop_name":        crop,
                "run_tag":          run_tag,
                "period_disp":      period_disp,
                "status":           district_status,
                "threshold":        t,
                "crop_area":        _m(area,      "crop_area_ha"),
                "crop_area_sieved": _m(area_siev, "crop_area_ha"),
                "dept_area":        dept_area,
                # Unsieved confusion matrix metrics
                "accuracy":         _m(cm, "accuracy"),
                "precision":        _m(cm, "precision"),
                "recall":           _m(cm, "recall"),
                "f1_score":         _m(cm, "f1_score"),
                # Sieved confusion matrix metrics
                "accuracy_sieved":  _m(cm_siev, "accuracy"),
                "precision_sieved": _m(cm_siev, "precision"),
                "recall_sieved":    _m(cm_siev, "recall"),
                "f1_score_sieved":  _m(cm_siev, "f1_score"),
            })

    return rows


# ══════════════════════════════════════════════════════════════════════
# EXCEL GENERATION
# ══════════════════════════════════════════════════════════════════════

# Style constants
_HDR_FILL  = PatternFill("solid", fgColor="1F4E79")   # dark blue
_HDR_FONT  = Font(bold=True, color="FFFFFF", size=10)
_SUB_FILL  = PatternFill("solid", fgColor="2E75B6")   # medium blue  (sub-header)
_SUB_FONT  = Font(bold=True, color="FFFFFF", size=10)

_DIST_FILL  = PatternFill("solid", fgColor="D6E4F7")   # light blue  (district first row)
_ALT_FILL   = PatternFill("solid", fgColor="EBF3FB")   # very light blue (alt rows)
_WHITE_FILL = PatternFill("solid", fgColor="FFFFFF")

_NOTFOUND_FILL = PatternFill("solid", fgColor="FFE0E0")  # light red for Not Found

_CENTER  = Alignment(horizontal="center", vertical="center", wrap_text=True)
_LEFT    = Alignment(horizontal="left",   vertical="center", wrap_text=True)

_THIN = Side(style="thin", color="AAAAAA")
_THIN_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)

_NUM_FMT = "#,##0.00"   # two decimal places with thousands separator


def _apply_header_style(cell, fill=None, font=None, alignment=None):
    if fill:      cell.fill      = fill
    if font:      cell.font      = font
    if alignment: cell.alignment = alignment
    cell.border = _THIN_BORDER


def _apply_data_style(cell, fill=None, number_format=None, alignment=None):
    cell.fill   = fill or _WHITE_FILL
    cell.border = _THIN_BORDER
    cell.alignment = alignment or _CENTER
    if number_format:
        cell.number_format = number_format


def write_excel(rows: list[dict], output_path: str, crop_name: str = "Soybean"):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Classification Report"

    # ── Column definitions ──────────────────────────────────────────────
    COLS = [
        # (header_label, width)
        ("District Name",                             18),
        ("Type of Classification",                    22),
        ("GT Mask Used",                              22),
        ("Run Time Period",                           22),
        ("Status",                                    30),
        ("Probability\nThreshold",                    12),
        (f"Prediction {crop_name} Area\n(in Ha)",          22),
        (f"Prediction {crop_name} Area\nSieved (in Ha)",  22),
        (f"Department {crop_name}\nDeclared Area (in Ha)", 22),
        ("Accuracy",        13),
        ("Precision",       13),
        ("Recall",          13),
        ("f1-score",        13),
        ("Accuracy\n(Sieved)",   14),
        ("Precision\n(Sieved)",  14),
        ("Recall\n(Sieved)",     14),
        ("f1-score\n(Sieved)",   14),
    ]

    N_COLS = len(COLS)

    # ── Group rows by (district, crop, period) ──────────────────────────
    # Preserves the order from DISTRICT_JOBS
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["district"], r["crop_name"], r["period_disp"])
        groups.setdefault(key, []).append(r)

    # ── Row 1 : main header ─────────────────────────────────────────────
    ws.row_dimensions[1].height = 40
    for col_idx, (label, width) in enumerate(COLS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=label)
        _apply_header_style(cell, fill=_HDR_FILL, font=_HDR_FONT, alignment=_CENTER)
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    ws.freeze_panes = "A2"   # freeze header

    current_row = 2

    # ── One block per district group ────────────────────────────────────
    for group_idx, ((district, crop, period_disp), group_rows) in enumerate(groups.items()):
        n_thr = len(group_rows)
        first_data_row = current_row
        last_data_row  = current_row + n_thr - 1

        for local_idx, row in enumerate(group_rows):
            r = current_row
            ws.row_dimensions[r].height = 18

            # Decide fill: first row of district = _DIST_FILL, alternating after
            fill = _DIST_FILL if local_idx == 0 else (_ALT_FILL if local_idx % 2 == 0 else _WHITE_FILL)

            # Fixed columns (written only on first row, will be merged)
            fixed_values = [
                row["district"],
                f"{row['crop_name']} Crop",
                row["run_tag"],
                row["period_disp"],
                row["status"],
            ]
            for col_idx, val in enumerate(fixed_values, start=1):
                cell = ws.cell(row=r, column=col_idx,
                               value=val if local_idx == 0 else None)
                _apply_data_style(cell, fill=fill, alignment=_CENTER)

            # Threshold column
            cell = ws.cell(row=r, column=6, value=row["threshold"])
            cell.number_format = "0.00"
            _apply_data_style(cell, fill=fill, alignment=_CENTER)

            # Area columns (7-8) — numeric or "Not Found"
            area_cols = [
                (7, row["crop_area"],        _NUM_FMT),
                (8, row["crop_area_sieved"], _NUM_FMT),
            ]
            for col_idx, val, fmt in area_cols:
                is_not_found = val == "Not Found"
                cell = ws.cell(row=r, column=col_idx,
                               value=val if not is_not_found else "Not Found")
                cell_fill = _NOTFOUND_FILL if is_not_found else fill
                _apply_data_style(cell, fill=cell_fill, alignment=_CENTER,
                                  number_format=fmt if not is_not_found else None)

            # Department declared area (col 9) — on first row of group only
            dept_val = row["dept_area"] if local_idx == 0 else None
            cell = ws.cell(row=r, column=9, value=dept_val)
            _apply_data_style(cell, fill=fill, alignment=_CENTER,
                              number_format=_NUM_FMT if dept_val != "" and dept_val is not None else None)

            # Metric columns (10-13) unsieved CM, (14-17) sieved CM
            metric_vals = [
                (10, row["accuracy"]),
                (11, row["precision"]),
                (12, row["recall"]),
                (13, row["f1_score"]),
                (14, row["accuracy_sieved"]),
                (15, row["precision_sieved"]),
                (16, row["recall_sieved"]),
                (17, row["f1_score_sieved"]),
            ]
            for col_idx, val in metric_vals:
                is_not_found = val == "Not Found"
                cell = ws.cell(row=r, column=col_idx,
                               value=val if not is_not_found else "Not Found")
                cell_fill = _NOTFOUND_FILL if is_not_found else fill
                _apply_data_style(cell, fill=cell_fill, alignment=_CENTER,
                                  number_format="0.00" if not is_not_found else None)

            current_row += 1

        # Merge fixed columns vertically over all threshold rows
        if n_thr > 1:
            for col_idx in range(1, 6):    # District, Type, GT Mask, Period, Status
                ws.merge_cells(
                    start_row=first_data_row, start_column=col_idx,
                    end_row=last_data_row,   end_column=col_idx,
                )
                # Re-apply style to merged cell (openpyxl requires top-left cell)
                cell = ws.cell(row=first_data_row, column=col_idx)
                cell.fill      = _DIST_FILL
                cell.font      = Font(bold=True, size=10)
                cell.alignment = _CENTER
                cell.border    = _THIN_BORDER

            # Also merge dept declared area column
            ws.merge_cells(
                start_row=first_data_row, start_column=9,
                end_row=last_data_row,   end_column=9,
            )
            cell = ws.cell(row=first_data_row, column=9)
            cell.fill      = _DIST_FILL
            cell.alignment = _CENTER
            cell.border    = _THIN_BORDER

        # Add a blank separator row between district groups
        if group_idx < len(groups) - 1:
            for col_idx in range(1, N_COLS + 1):
                cell = ws.cell(row=current_row, column=col_idx, value=None)
                cell.fill   = PatternFill("solid", fgColor="E8E8E8")
                cell.border = _THIN_BORDER
            ws.row_dimensions[current_row].height = 6
            current_row += 1

    # ── Auto-fit row heights for header ────────────────────────────────
    ws.row_dimensions[1].height = 45

    wb.save(output_path)
    print(f"\nExcel report saved: {output_path}")
    print(f"Rows written: {current_row - 2}  (excluding header + separators)")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    if not DISTRICT_JOBS:
        print("ERROR: DISTRICT_JOBS is empty.")
        sys.exit(1)

    crop_names = {j["crop_name"] for j in DISTRICT_JOBS}
    crop_label = next(iter(crop_names))

    print("=" * 65)
    print(f"  Districts  : {[j['district'] for j in DISTRICT_JOBS]}")
    print(f"  Crop       : {crop_label}")
    print(f"  Thresholds : {THRESHOLDS}")
    print(f"  S3 bucket  : {S3_BUCKET}")
    print(f"  Output     : {OUTPUT_EXCEL}")
    print("=" * 65)

    rows = collect_rows(DISTRICT_JOBS, DEPT_DECLARED_AREA, THRESHOLDS)

    if not rows:
        print("No data rows collected — check S3 paths and credentials.")
        sys.exit(1)

    write_excel(rows, OUTPUT_EXCEL, crop_name=crop_label)


if __name__ == "__main__":
    main()
