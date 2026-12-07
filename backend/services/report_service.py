"""PDF & CSV Analytics Report Generator using ReportLab and Matplotlib."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _build_comparison_chart_png(experiments: List[dict], out_png: Path) -> Path:
    codes = [e["code"] for e in experiments]
    motas = [e["mota_mean"] for e in experiments]
    idf1s = [e["idf1_mean"] for e in experiments]
    fps_vals = [e["fps_mean"] for e in experiments]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.3), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    x = range(len(codes))
    width = 0.36
    ax1.set_facecolor("#1e293b")
    ax1.bar([i - width / 2 for i in x], motas, width, label="MOTA (%)", color="#06b6d4")
    ax1.bar([i + width / 2 for i in x], idf1s, width, label="IDF1 (%)", color="#34d399")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(codes, color="#e2e8f0", fontsize=9)
    ax1.tick_params(axis="y", colors="#cbd5e1", labelsize=8)
    ax1.set_ylim(0, 108)
    ax1.set_title("Tracking Accuracy (MOTA & IDF1)", color="#f8fafc", fontsize=10, fontweight="bold")
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.25, color="#94a3b8")

    ax2.set_facecolor("#1e293b")
    ax2.plot(codes, fps_vals, marker="o", linewidth=2.2, color="#f59e0b", label="FPS")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(codes, color="#e2e8f0", fontsize=9)
    ax2.tick_params(axis="y", colors="#cbd5e1", labelsize=8)
    ax2.set_title("Inference Throughput (FPS)", color="#f8fafc", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.25, color="#94a3b8")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def generate_pdf_report(
    out_pdf_path: Path,
    job_data: Optional[dict],
    experiments: List[dict],
    recommendation: dict,
) -> Path:
    """Create a polished PDF report with video metadata, configs, metrics, chart, and recommendation."""
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_pdf_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TVTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0e7490"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "TVH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "TVBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )

    story = []
    story.append(Paragraph("TrackVision AI — Multi-Object Tracking & Research Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | "
            "Adaptive Data Preprocessing & Augmentation Evaluation Platform",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    if job_data:
        story.append(Paragraph("1. Video & Tracking Job Summary", h2_style))
        v_rows = [
            ["Video Name", str(job_data.get("video_name", "N/A")), "Camera Location", str(job_data.get("camera_location", "N/A"))],
            ["Resolution", str(job_data.get("resolution", "N/A")), "Source FPS / Duration", f"{job_data.get('source_fps', 0)} FPS / {job_data.get('duration_sec', 0)}s"],
            ["Profile Used", str(job_data.get("profile_code", "E6")), "Environment Detected", str(job_data.get("environment_condition", "normal")).upper()],
            ["Unique People Tracked", str(job_data.get("unique_people_tracked", 0)), "Identity Switches", str(job_data.get("identity_switches", 0))],
            ["MOTA / IDF1", f"{job_data.get('mota', 0)}% / {job_data.get('idf1', 0)}%", "Processing FPS", f"{job_data.get('processing_fps', 0)} FPS"],
        ]
        t_vid = Table(v_rows, colWidths=[3.8 * cm, 5.0 * cm, 4.0 * cm, 4.8 * cm])
        t_vid.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e2e8f0")),
                    ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#e2e8f0")),
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(t_vid)
        story.append(Spacer(1, 6))

        prep = job_data.get("preprocessing_config", {})
        aug = job_data.get("augmentation_config", {})
        story.append(Paragraph("2. Preprocessing & Training Augmentation Configuration", h2_style))
        cfg_rows = [
            ["Inference Preprocessing", f"Resize={prep.get('resize_preset', 'native')}, Norm={prep.get('normalization', False)}, Denoise={prep.get('noise_reduction', False)}, CLAHE={prep.get('clahe_contrast', False)}"],
            ["Training Augmentation", f"HFlip={aug.get('horizontal_flip', False)}, Scale={aug.get('scaling', False)}, Brightness={aug.get('brightness_variation', 'none')}, Occlusion={aug.get('occlusion_simulation', False)}"],
        ]
        t_cfg = Table(cfg_rows, colWidths=[4.2 * cm, 13.4 * cm])
        t_cfg.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#ecfeff")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(t_cfg)

    if experiments:
        story.append(Paragraph("3. Research Experiment Comparison (E1–E7)", h2_style))
        exp_rows = [["Code", "Configuration", "Preprocessing", "Augmentation", "MOTA %", "IDF1 %", "IDSW", "FPS"]]
        for e in experiments:
            exp_rows.append(
                [
                    e["code"],
                    e["name"][:28],
                    e.get("preprocessing_label", "")[:22],
                    e.get("augmentation_label", "")[:22],
                    f"{e['mota_mean']:.2f}",
                    f"{e['idf1_mean']:.2f}",
                    f"{e['id_switches_mean']:.1f}",
                    f"{e['fps_mean']:.1f}",
                ]
            )
        t_exp = Table(exp_rows, colWidths=[1.2 * cm, 4.1 * cm, 3.2 * cm, 3.3 * cm, 1.5 * cm, 1.5 * cm, 1.4 * cm, 1.4 * cm])
        t_exp.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(t_exp)
        story.append(Spacer(1, 8))

        chart_png = out_pdf_path.with_suffix(".chart.png")
        _build_comparison_chart_png(experiments, chart_png)
        story.append(Image(str(chart_png), width=17.4 * cm, height=6.2 * cm))

    story.append(Paragraph("4. Best-Performing Configuration & Recommendation", h2_style))
    story.append(
        Paragraph(
            recommendation.get("summary", "E6/E7 recommended based on MOTA, IDF1, IDSW, and FPS tradeoffs."),
            body_style,
        )
    )

    doc.build(story)
    return out_pdf_path


def generate_csv_report(job_data: Optional[dict], experiments: List[dict]) -> str:
    """Serialize job metrics and E1..E7 experiment comparison into downloadable CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf)

    if job_data:
        writer.writerow(["SECTION", "VIDEO TRACKING SUMMARY"])
        writer.writerow(["Video Name", job_data.get("video_name", "")])
        writer.writerow(["Camera Location", job_data.get("camera_location", "")])
        writer.writerow(["Resolution", job_data.get("resolution", "")])
        writer.writerow(["Profile", job_data.get("profile_code", "")])
        writer.writerow(["Environment", job_data.get("environment_condition", "")])
        writer.writerow(["Unique People Tracked", job_data.get("unique_people_tracked", 0)])
        writer.writerow(["Identity Switches", job_data.get("identity_switches", 0)])
        writer.writerow(["MOTA (%)", job_data.get("mota", 0)])
        writer.writerow(["IDF1 (%)", job_data.get("idf1", 0)])
        writer.writerow(["Processing FPS", job_data.get("processing_fps", 0)])
        writer.writerow([])

    writer.writerow(["SECTION", "EXPERIMENT COMPARISON"])
    writer.writerow(["Code", "Name", "Preprocessing", "Augmentation", "MOTA_Mean(%)", "MOTA_Std", "IDF1_Mean(%)", "IDF1_Std", "ID_Switches_Mean", "FPS_Mean", "Precision(%)", "Recall(%)"])
    for e in experiments:
        writer.writerow(
            [
                e["code"],
                e["name"],
                e.get("preprocessing_label", ""),
                e.get("augmentation_label", ""),
                e["mota_mean"],
                e.get("mota_std", 0),
                e["idf1_mean"],
                e.get("idf1_std", 0),
                e["id_switches_mean"],
                e["fps_mean"],
                e.get("precision_mean", 0),
                e.get("recall_mean", 0),
            ]
        )
    return buf.getvalue()
