"""
Generate classic impact-font meme images for the C301 Diabetes-MLP app.
No internet required. Outputs PNGs into app/assets/.

Run:  python _build/generate_memes.py
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 900, 600

# ---- font handling -----------------------------------------------------------
def load_font(size):
    candidates = [
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def wrap(draw, text, font, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_outlined(draw, xy, line, font, anchor="mm"):
    x, y = xy
    for dx in (-3, -2, 0, 2, 3):
        for dy in (-3, -2, 0, 2, 3):
            draw.text((x + dx, y + dy), line, font=font, fill="black", anchor=anchor)
    draw.text((x, y), line, font=font, fill="white", anchor=anchor)


def meme(name, top, bottom, bg=(15, 23, 42), accent=(56, 189, 248)):
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    # simple decorative band so it doesn't look empty
    d.rectangle([0, H // 2 - 90, W, H // 2 + 90], fill=(accent[0] // 4, accent[1] // 4, accent[2] // 4))
    d.ellipse([W // 2 - 70, H // 2 - 70, W // 2 + 70, H // 2 + 70], outline=accent, width=8)
    d.text((W // 2, H // 2), "C301", font=load_font(52), fill=accent, anchor="mm")

    font = load_font(58)
    for text, y0, anchor in [(top.upper(), 20, "ma"), (bottom.upper(), H - 20, "md")]:
        lines = wrap(d, text, font, W - 60)
        if anchor == "ma":
            y = y0
            for ln in lines:
                draw_outlined(d, (W // 2, y), ln, font, anchor="ma")
                y += 64
        else:
            y = y0
            for ln in reversed(lines):
                draw_outlined(d, (W // 2, y), ln, font, anchor="md")
                y -= 64
    img.save(OUT / name)
    print("wrote", OUT / name)


MEMES = [
    ("meme_doctors_aside.png",
     "Doctors: 7 years of med school",
     "Engineers: 40 epochs and a sigmoid"),
    ("meme_accuracy.png",
     "Us: 97% accuracy!!",
     "Also us: HbA1c was literally the diagnosis"),
    ("meme_imbalance.png",
     "'Predict not-diabetic' every single time",
     "Congratulations, 91.5% accuracy"),
    ("meme_false_negative.png",
     "Model: low probability, you're fine",
     "The false negative walking out of the clinic"),
    ("meme_overfit.png",
     "Train acc 0.9715, val acc 0.9706",
     "Overfitting could NOT be reached"),
    ("meme_dedup.png",
     "Forgot to drop 3854 duplicate rows",
     "Same patient in train AND test, nice"),
    ("meme_relu.png",
     "Why is nothing learning",
     "Bro used linear activation on every layer"),
    ("meme_c301.png",
     "Group C301 at 3am before submission",
     "'the model is flawless' - the model: NaN loss"),
]

if __name__ == "__main__":
    for args in MEMES:
        meme(*args)
    print("all memes generated ->", OUT)
