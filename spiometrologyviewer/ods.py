"""Read an OpenDocument spreadsheet (.ods) without extra packages: {sheet name: rows of cell texts}.

Only what the import of the spectrometer overview needs: the text of each cell (as shown), repeated
rows and columns expanded (trailing empty ones dropped)."""
import zipfile
import xml.etree.ElementTree as ET

_T = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
MAX_REPEAT = 200   # an empty row / column repeated to the end of the sheet is not expanded beyond this


def _cell_text(cell):
    return "\n".join("".join(p.itertext()) for p in cell.iter(_TEXT + "p")).strip()


def read(path):
    """{sheet: [[cell text, ...], ...]} in sheet order."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("content.xml"))
    sheets = {}
    for table in root.iter(_T + "table"):
        rows = []
        for row in table.iter(_T + "table-row"):
            cells = []
            for cell in row:
                if cell.tag not in (_T + "table-cell", _T + "covered-table-cell"):
                    continue
                n = min(int(cell.get(_T + "number-columns-repeated", "1")), MAX_REPEAT)
                cells += [_cell_text(cell)] * n
            while cells and not cells[-1]:
                cells.pop()
            n = min(int(row.get(_T + "number-rows-repeated", "1")), MAX_REPEAT)
            rows += [list(cells) for _ in range(n)]
        while rows and not rows[-1]:
            rows.pop()
        sheets[table.get(_T + "name")] = rows
    return sheets
