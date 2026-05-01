from PIL import Image
import os

files = [
    r"C:\Users\Administrator\Desktop\top features importances.png",
    r"C:\Users\Administrator\Desktop\Final evaluation.png",
    r"C:\Users\Administrator\Desktop\Figure_234.png",
]
os.makedirs(r"C:\Users\Administrator\Desktop\output", exist_ok=True)
for f in files:
    img = Image.open(f).convert("RGB")
    basename = os.path.splitext(os.path.basename(f))[0]
    out = os.path.join(r"C:\Users\Administrator\Desktop\output", basename + "_rgb.jpg")
    img.save(out, "JPEG", quality=90)
    print("Saved:", out)