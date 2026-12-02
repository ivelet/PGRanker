#!/usr/bin/env python3
"""Create a simple multi-sheet XLSX workbook from TSV files using the stdlib."""
from __future__ import annotations

import csv
import re
import zipfile
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring


def _column_name(number: int) -> str:
    result = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _xml(element: Element) -> bytes:
    return b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' + tostring(element, encoding="utf-8")


def build_workbook(inputs: list[tuple[str, Path]], output: Path) -> None:
    """Write one worksheet per ``(sheet_name, TSV path)`` pair."""
    output.parent.mkdir(parents=True, exist_ok=True)
    content_types = Element("Types", xmlns="http://schemas.openxmlformats.org/package/2006/content-types")
    SubElement(content_types, "Default", Extension="rels", ContentType="application/vnd.openxmlformats-package.relationships+xml")
    SubElement(content_types, "Default", Extension="xml", ContentType="application/xml")
    SubElement(content_types, "Override", PartName="/xl/workbook.xml", ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml")
    SubElement(content_types, "Override", PartName="/xl/styles.xml", ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml")

    relationships = Element("Relationships", xmlns="http://schemas.openxmlformats.org/package/2006/relationships")
    SubElement(relationships, "Relationship", Id="rId1", Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument", Target="xl/workbook.xml")
    workbook = Element("workbook", xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main", attrib={"xmlns:r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships"})
    sheets = SubElement(workbook, "sheets")
    workbook_rels = Element("Relationships", xmlns="http://schemas.openxmlformats.org/package/2006/relationships")

    styles = Element("styleSheet", xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main")
    fonts = SubElement(styles, "fonts", count="3")
    SubElement(fonts, "font")
    bold_font = SubElement(fonts, "font"); SubElement(bold_font, "b")
    causal_font = SubElement(fonts, "font"); SubElement(causal_font, "b"); SubElement(causal_font, "color", rgb="FF9C0006")
    fills = SubElement(styles, "fills", count="2"); SubElement(fills, "fill")
    causal_fill = SubElement(fills, "fill"); pattern = SubElement(causal_fill, "patternFill", patternType="solid")
    SubElement(pattern, "fgColor", rgb="FFFFC7CE"); SubElement(pattern, "bgColor", indexed="64")
    borders = SubElement(styles, "borders", count="1"); SubElement(borders, "border")
    cell_xfs = SubElement(styles, "cellXfs", count="3")
    SubElement(cell_xfs, "xf", numFmtId="0", fontId="0", fillId="0", borderId="0", xfId="0")
    SubElement(cell_xfs, "xf", numFmtId="0", fontId="1", fillId="0", borderId="0", xfId="0", applyFont="1")
    SubElement(cell_xfs, "xf", numFmtId="0", fontId="2", fillId="1", borderId="0", xfId="0", applyFont="1", applyFill="1")

    worksheet_data = []
    used_names = set()
    for index, (requested_name, path) in enumerate(inputs, 1):
        name = re.sub(r"[\\/*?:\[\]]", "_", requested_name)[:31] or f"Sheet{index}"
        base = name; suffix = 2
        while name in used_names:
            name = f"{base[:28]}_{suffix}"; suffix += 1
        used_names.add(name)
        SubElement(sheets, "sheet", name=name, sheetId=str(index), attrib={"{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id":f"rId{index}"})
        SubElement(workbook_rels, "Relationship", Id=f"rId{index}", Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet", Target=f"worksheets/sheet{index}.xml")
        SubElement(content_types, "Override", PartName=f"/xl/worksheets/sheet{index}.xml", ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml")

        worksheet = Element("worksheet", xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main")
        views = SubElement(worksheet, "sheetViews"); view = SubElement(views, "sheetView", workbookViewId="0")
        SubElement(view, "pane", ySplit="1", topLeftCell="A2", activePane="bottomLeft", state="frozen")
        data = SubElement(worksheet, "sheetData")
        with path.open(newline="") as handle:
            for row_number, values in enumerate(csv.reader(handle, delimiter="\t"), 1):
                row = SubElement(data, "row", r=str(row_number))
                for column_number, raw_value in enumerate(values, 1):
                    if raw_value == "": continue
                    causal = "**" in raw_value
                    style = "2" if causal else ("1" if row_number == 1 else "0")
                    value = raw_value.replace("**", "")
                    reference = f"{_column_name(column_number)}{row_number}"
                    if column_number == 1 and row_number > 1 and value.isdigit():
                        cell = SubElement(row, "c", r=reference, s=style); SubElement(cell, "v").text=value
                    else:
                        cell = SubElement(row, "c", r=reference, t="inlineStr", s=style)
                        inline = SubElement(cell, "is"); SubElement(inline, "t").text=value
        worksheet_data.append(_xml(worksheet))

    SubElement(workbook_rels, "Relationship", Id=f"rId{len(inputs)+1}", Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles", Target="styles.xml")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", _xml(content_types))
        archive.writestr("_rels/.rels", _xml(relationships))
        archive.writestr("xl/workbook.xml", _xml(workbook))
        archive.writestr("xl/_rels/workbook.xml.rels", _xml(workbook_rels))
        archive.writestr("xl/styles.xml", _xml(styles))
        for index, data in enumerate(worksheet_data, 1): archive.writestr(f"xl/worksheets/sheet{index}.xml", data)
