"""Exports CSV et PDF, avec mise en forme sobre et journalisable."""
from __future__ import annotations

import io
from datetime import datetime, timezone
from xml.sax.saxutils import escape

import pandas as pd


def _clean(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if pd.isna(value):
            return ""
        return f"{value:,.2f}".replace(",", " ")
    text = str(value)
    return text if len(text) <= 120 else text[:117] + "…"


def dataframe_to_csv(df: pd.DataFrame, filename: str | None = None) -> tuple[bytes, str]:
    """CSV UTF-8 avec BOM pour une ouverture correcte dans Excel."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False, sep=";", lineterminator="\n")
    data = ("\ufeff" + buffer.getvalue()).encode("utf-8")
    name = filename or f"fraudguard_export_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.csv"
    return data, name


def dataframe_to_pdf(df: pd.DataFrame, title: str, subtitle: str = "",
                     filename: str | None = None,
                     max_rows: int | None = None) -> tuple[bytes, str]:
    """PDF paysage avec en-tête et tableau paginé.

    Par défaut, toutes les lignes du jeu filtré sont exportées. `max_rows` reste
    disponible pour un appelant qui souhaiterait volontairement borner un rapport.
    """
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    total_rows = len(df)
    frame = (df.head(max_rows) if max_rows is not None else df).copy()
    columns = [str(c) for c in frame.columns]
    data = [columns] + [[_clean(v) for v in row] for row in frame.itertuples(index=False, name=None)]

    buffer = io.BytesIO()
    page_size = landscape(A4)
    doc = SimpleDocTemplate(
        buffer, pagesize=page_size,
        leftMargin=10 * mm, rightMargin=10 * mm, topMargin=12 * mm, bottomMargin=12 * mm,
        title=title, author="FraudGuard AI",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FGTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=16, leading=19, alignment=TA_LEFT, spaceAfter=2,
        textColor=colors.HexColor("#0B1220"),
    )
    sub_style = ParagraphStyle(
        "FGSub", parent=styles["Normal"], fontName="Helvetica",
        fontSize=8.5, leading=11, textColor=colors.HexColor("#334155"),
    )
    cell_style = ParagraphStyle(
        "FGCell", parent=styles["Normal"], fontName="Helvetica",
        fontSize=6.6, leading=8, textColor=colors.HexColor("#0F172A"),
    )
    head_style = ParagraphStyle(
        "FGHead", parent=cell_style, fontName="Helvetica-Bold",
        textColor=colors.white,
    )

    story = [Paragraph(escape(title), title_style)]
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = f"{subtitle} · {total_rows} ligne(s) · généré le {generated} · FraudGuard AI"
    story.append(Paragraph(escape(meta), sub_style))
    story.append(Spacer(1, 6))

    if not data or len(data) == 1:
        story.append(Paragraph("Aucune donnée à exporter.", sub_style))
    else:
        usable = page_size[0] - 20 * mm
        ncols = max(len(columns), 1)
        col_width = max(usable / ncols, 18 * mm)
        widths = [col_width] * ncols
        if col_width * ncols > usable:
            widths = [usable / ncols] * ncols
        table_rows = [[Paragraph(escape(str(c)), head_style) for c in data[0]]]
        for row in data[1:]:
            table_rows.append([Paragraph(escape(c), cell_style) for c in row])
        table = Table(table_rows, colWidths=widths, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(table)
        if max_rows is not None and total_rows > max_rows:
            story.append(Spacer(1, 6))
            story.append(Paragraph(
                f"PDF limité aux {max_rows} premières lignes. Utilisez l'export CSV pour "
                f"obtenir les {total_rows} lignes.",
                sub_style,
            ))

    def _footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(10 * mm, 6 * mm, "FraudGuard AI — Secure. Detect. Protect.")
        canvas.drawRightString(page_size[0] - 10 * mm, 6 * mm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    name = filename or f"fraudguard_export_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.pdf"
    return buffer.getvalue(), name
