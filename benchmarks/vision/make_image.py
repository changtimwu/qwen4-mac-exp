"""Draw the test image: an invoice number, a total, and a red circle, blue square and green triangle.
Usage: python3 make_image.py out.png   (needs Pillow; Splash's bundled Python has it)"""
import sys
from PIL import Image, ImageDraw, ImageFont
img = Image.new("RGB", (800, 500), "white")
d = ImageDraw.Draw(img)
try:
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 56)
    s = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 32)
except Exception:
    f = s = ImageFont.load_default()
d.text((40, 30), "INVOICE #A-7319", fill="black", font=f)
d.text((40, 110), "Total: $4,826.50", fill="black", font=s)
d.ellipse((60, 200, 260, 400), fill="red")
d.rectangle((320, 200, 520, 400), fill="blue")
d.polygon([(680, 200), (580, 400), (780, 400)], fill="green")
img.save(sys.argv[1])
