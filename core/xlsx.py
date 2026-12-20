"""Lightweight stdlib-only .xlsx worksheet reader."""

from __future__ import annotations

import posixpath
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


SPREADSHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFFICE_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def normalize_text(value: object) -> str:
    return " ".join(str(value).strip().split())


def compact_column_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def find_column(headers: list[str], aliases: tuple[str, ...]) -> str | None:
    alias_keys = {compact_column_name(alias) for alias in aliases}
    for header in headers:
        if compact_column_name(header) in alias_keys:
            return header
    return None


def _cell_column_index(cell_ref: str | None) -> int | None:
    if not cell_ref:
        return None
    match = re.match(r"([A-Z]+)", cell_ref.upper())
    if not match:
        return None
    index = 0
    for char in match.group(1):
        index = index * 26 + ord(char) - ord("A") + 1
    return index - 1


def _xml_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return "".join(item.text or "" for item in element.iter(f"{{{SPREADSHEET_NS}}}t"))


def _read_shared_strings(workbook: zipfile.ZipFile) -> list[str]:
    try:
        shared_strings_xml = workbook.read("xl/sharedStrings.xml")
    except KeyError:
        return []

    root = ET.fromstring(shared_strings_xml)
    return [_xml_text(item) for item in root.findall(f"{{{SPREADSHEET_NS}}}si")]


def _first_sheet_path(workbook: zipfile.ZipFile) -> str:
    try:
        workbook_xml = workbook.read("xl/workbook.xml")
        workbook_rels_xml = workbook.read("xl/_rels/workbook.xml.rels")
    except KeyError:
        return "xl/worksheets/sheet1.xml"

    root = ET.fromstring(workbook_xml)
    sheet = root.find(f".//{{{SPREADSHEET_NS}}}sheet")
    if sheet is None:
        return "xl/worksheets/sheet1.xml"

    rel_id = sheet.attrib.get(f"{{{OFFICE_REL_NS}}}id")
    if not rel_id:
        return "xl/worksheets/sheet1.xml"

    rels_root = ET.fromstring(workbook_rels_xml)
    for relationship in rels_root.findall(f"{{{PACKAGE_REL_NS}}}Relationship"):
        if relationship.attrib.get("Id") != rel_id:
            continue
        target = relationship.attrib.get("Target", "")
        if target.startswith("/"):
            return target.lstrip("/")
        return posixpath.normpath(posixpath.join("xl", target))

    return "xl/worksheets/sheet1.xml"


def _cell_value(cell: ET.Element, shared_strings: list[str]) -> str:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return _xml_text(cell.find(f"{{{SPREADSHEET_NS}}}is"))

    value_element = cell.find(f"{{{SPREADSHEET_NS}}}v")
    if value_element is None or value_element.text is None:
        return ""
    value = value_element.text

    if cell_type == "s":
        try:
            return shared_strings[int(value)]
        except (IndexError, ValueError):
            return ""
    return value


def read_xlsx_rows(path: Path) -> list[list[str]]:
    """Read all rows from the first worksheet of an .xlsx file as normalized strings."""
    try:
        with zipfile.ZipFile(path) as workbook:
            shared_strings = _read_shared_strings(workbook)
            sheet_xml = workbook.read(_first_sheet_path(workbook))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{path} is not a valid .xlsx file.") from exc
    except KeyError as exc:
        raise ValueError(f"{path} does not contain a readable worksheet.") from exc

    root = ET.fromstring(sheet_xml)
    rows: list[list[str]] = []
    for row in root.findall(f".//{{{SPREADSHEET_NS}}}sheetData/{{{SPREADSHEET_NS}}}row"):
        values: dict[int, str] = {}
        next_column = 0
        for cell in row.findall(f"{{{SPREADSHEET_NS}}}c"):
            column = _cell_column_index(cell.attrib.get("r"))
            if column is None:
                column = next_column
            values[column] = normalize_text(_cell_value(cell, shared_strings))
            next_column = column + 1
        if values:
            rows.append([values.get(index, "") for index in range(max(values) + 1)])
        else:
            rows.append([])
    return rows
