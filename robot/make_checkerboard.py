#!/usr/bin/env python3
"""Write the calibration checkerboard as a US Letter landscape PDF (10 x 7 squares of 25 mm = 9 x 6 inner corners).

    python robot/make_checkerboard.py        # -> docs/checkerboard_letter_9x6_25mm.pdf

Print at 100 % ("Actual size", NOT "Fit to page"), then measure the 100 mm bar.
The PDF is written by hand (filled rectangles in points), so no PDF library is needed.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "checkerboard_letter_9x6_25mm.pdf")

COLS, ROWS, SQUARE = 10, 7, 25.0        # squares, mm
PAGE_W, PAGE_H = 279.4, 215.9           # US Letter landscape, mm
PT = 72 / 25.4                          # points per mm

x0 = (PAGE_W - COLS * SQUARE) / 2       # board centred on the page
y0 = (PAGE_H - ROWS * SQUARE) / 2


def rect(x, y, w, h):
    return "%.4f %.4f %.4f %.4f re f" % (x * PT, y * PT, w * PT, h * PT)


draw = ["0 g"]                                                  # black
for r in range(ROWS):
    for c in range(COLS):
        if (r + c) % 2 == 0:
            draw.append(rect(x0 + c * SQUARE, y0 + r * SQUARE, SQUARE, SQUARE))
draw.append(rect(x0, 9.0, 100.0, 0.5))                          # 100 mm bar with end ticks, below the board
draw.append(rect(x0, 7.5, 0.3, 3.5))
draw.append(rect(x0 + 99.7, 7.5, 0.3, 3.5))
draw.append("BT /F1 8 Tf %.2f %.2f Td (This bar must measure 100 mm. Print at 100 %%, not Fit to page. "
            "9 x 6 inner corners, 25 mm squares.) Tj ET" % ((x0 + 103) * PT, 8.3 * PT))
stream = "\n".join(draw)

objects = [
    "<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
    "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
    % (PAGE_W * PT, PAGE_H * PT),
    "<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
]
pdf = "%PDF-1.4\n"
offsets = []
for i, body in enumerate(objects):
    offsets.append(len(pdf))
    pdf += "%d 0 obj\n%s\nendobj\n" % (i + 1, body)
xref = len(pdf)
pdf += "xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
for o in offsets:
    pdf += "%010d 00000 n \n" % o
pdf += "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
with open(OUT, "wb") as f:
    f.write(pdf.encode("ascii"))
print("wrote", os.path.normpath(OUT))
