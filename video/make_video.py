"""Builds the video from video_text.py and the figures in paper/figures/ and figures/.

  python video/make_video.py                writes  video/out/phantom-humility-silent.mp4
                                              video/out/phantom-humility-cues.mp4   (script on screen, for recording)
                                              video/out/narration.txt, video/out/timings.txt
  python video/make_video.py --final        refuses while any text still contains TODO

Run with the Python that has imageio + imageio_ffmpeg + Pillow (nothing is installed by this script).
"""
import sys
import textwrap
from pathlib import Path

import imageio
from PIL import Image, ImageDraw, ImageFont

import video_text as VT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video" / "out"
W, H, FPS = 1920, 1080, 15
WPS, PAUSE, MIN_SCENE = 2.4, 1.4, 6.0   # words per second, pause after each scene, shortest scene
FONTS = "C:/Windows/Fonts/"
BG, CREAM, MUTED, CARD = (20, 32, 27), (244, 241, 232), (159, 181, 170), (255, 255, 255)
ORANGE, BLUE, GREEN = (231, 102, 36), (106, 171, 241), (130, 196, 160)


def font(size, weight="regular"):
    name = {"regular": "segoeui.ttf", "semibold": "seguisb.ttf", "bold": "segoeuib.ttf", "mono": "consola.ttf"}[weight]
    return ImageFont.truetype(FONTS + name, size)


def duration(scene):
    return max(MIN_SCENE, len(scene["narration"].split()) / WPS + PAUSE)


def wrap(draw, text, fnt, width):
    lines, line = [], ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if draw.textlength(trial, font=fnt) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + [line]


def paste_card(img, path, box, pad=26):
    """White rounded card holding a figure, scaled to fit `box` = (x, y, w, h)."""
    x, y, w, h = box
    if not (ROOT / path).exists():  # draft only: --final refuses before getting here
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((x, y, x + w, y + h), 28, outline=MUTED, width=4)
        d.text((x + 60, y + h // 2 - 30), f"figure pending: {path}", font=font(48), fill=MUTED)
        return x, y, w, h
    pic = Image.open(ROOT / path).convert("RGB")
    s = min((w - 2 * pad) / pic.width, (h - 2 * pad) / pic.height)
    pic = pic.resize((int(pic.width * s), int(pic.height * s)), Image.LANCZOS)
    cw, ch = pic.width + 2 * pad, pic.height + 2 * pad
    cx, cy = x + (w - cw) // 2, y + (h - ch) // 2
    ImageDraw.Draw(img).rounded_rectangle((cx, cy, cx + cw, cy + ch), 28, fill=CARD)
    img.paste(pic, (cx + pad, cy + pad))
    return cx, cy, cw, ch


def headline(d, text, y=70, size=62):
    fnt = font(size, "semibold")
    for i, line in enumerate(wrap(d, text, fnt, W - 200)):
        d.text((100, y + i * (size + 10)), line, font=fnt, fill=CREAM)


def base(scene):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    k = scene["kind"]
    d.text((100, H - 62), "Phantom Humility  ·  AI Alignment Hackathon in Brazil  ·  Track 4",
           font=font(24), fill=(110, 135, 124))
    if k == "title":
        d.text((100, 330), scene["headline"], font=font(168, "bold"), fill=CREAM)
        d.text((108, 560), scene["sub"], font=font(66), fill=GREEN)
        d.rounded_rectangle((108, 300, 428, 308), 4, fill=ORANGE)
    elif k == "image":
        headline(d, scene["headline"])
        paste_card(img, scene["image"], (100, 190, W - 200, 690))
        d.text((100, 905), scene.get("caption", ""), font=font(44, "semibold"), fill=GREEN)
    elif k == "cards":
        headline(d, scene["headline"])
        for x, (title, body), col in ((100, scene["left"], ORANGE), (990, scene["right"], BLUE)):
            d.rounded_rectangle((x, 260, x + 830, 760), 30, fill=(30, 48, 41))
            d.rounded_rectangle((x, 260, x + 830, 276), 8, fill=col)
            d.text((x + 50, 320), title, font=font(78, "bold"), fill=col)
            for i, line in enumerate(wrap(d, body, font(46), 730)):
                d.text((x + 50, 450 + i * 62), line, font=font(46), fill=CREAM)
        d.text((100, 830), scene["caption"], font=font(48, "semibold"), fill=GREEN)
    elif k == "theory":
        headline(d, scene["headline"])
        paste_card(img, scene["image"], (100, 190, 1020, 760))
        for y, (big, small), col in ((260, scene["stat1"], ORANGE), (600, scene["stat2"], BLUE)):
            d.text((1190, y), big, font=font(120, "bold"), fill=col)
            d.text((1196, y + 150), small, font=font(40), fill=CREAM)
    elif k == "prereg":
        headline(d, scene["headline"])
        d.rounded_rectangle((100, 280, W - 100, 700), 28, fill=(30, 48, 41))
        d.text((170, 340), scene["line1"], font=font(84, "mono"), fill=CREAM)
        d.text((170, 480), scene["line2"], font=font(60), fill=GREEN)
        d.text((170, 580), scene["line3"], font=font(48, "mono"), fill=MUTED)
    elif k == "takeaway":
        headline(d, scene["headline"], size=76)
        y = 330
        for b in scene["bullets"]:
            d.ellipse((104, y + 20, 124, y + 40), fill=ORANGE)
            for line in wrap(d, b, font(46), W - 340):
                d.text((160, y), line, font=font(46), fill=CREAM)
                y += 62
            y += 30
        d.text((100, 880), scene["line3"], font=font(54, "mono"), fill=GREEN)
    return img


def with_cue(img, scene, idx, n, t, total):
    """Teleprompter overlay: the scene's narration plus a progress bar."""
    img = img.copy()
    ov = Image.new("RGBA", (W, 250), (0, 0, 0, 205))
    img.paste(ov, (0, H - 250), ov)
    d = ImageDraw.Draw(img)
    fnt = font(40, "semibold")
    for i, line in enumerate(wrap(d, scene["narration"], fnt, W - 220)[:4]):
        d.text((110, H - 235 + i * 52), line, font=fnt, fill=(255, 235, 120))
    frac = min(1.0, t / total)
    d.rectangle((0, H - 12, int(W * frac), H), fill=ORANGE)
    d.text((W - 520, 28), f"SCENE {idx + 1}/{n}   {int(t // 60)}:{int(t % 60):02d} / {int(total // 60)}:{int(total % 60):02d}",
           font=font(34, "bold"), fill=(255, 235, 120))
    return img


def render(cues):
    scenes = VT.SCENES
    durs = [duration(s) for s in scenes]
    total = sum(durs)
    bases = [base(s) for s in scenes]
    name = "phantom-humility-cues.mp4" if cues else "phantom-humility-silent.mp4"
    path = OUT / name
    writer = imageio.get_writer(str(path), fps=FPS, codec="libx264", pixelformat="yuv420p",
                                macro_block_size=None, ffmpeg_params=["-crf", "20", "-preset", "veryfast"])
    t0 = 0.0
    for i, (s, b, dur) in enumerate(zip(scenes, bases, durs)):
        frames = int(round(dur * FPS))
        for f in range(frames):
            t = f / FPS
            fade = min(1.0, t / 0.5, (dur - t) / 0.35)
            frame = Image.blend(Image.new("RGB", (W, H), BG), b, max(0.0, fade)) if fade < 1 else b
            if cues:
                frame = with_cue(frame, s, i, len(scenes), t0 + t, total)
            writer.append_data(__import__("numpy").asarray(frame))
        t0 += dur
    writer.close()
    return path, durs, total


def main():
    final = "--final" in sys.argv
    if final:
        bad = [s["id"] for s in VT.SCENES if any("TODO" in str(v) for v in s.values())]
        if bad:
            sys.exit(f"Refusing --final: TODO left in scenes {bad}")
        gone = [s["image"] for s in VT.SCENES if "image" in s and not (ROOT / s["image"]).exists()]
        if gone:
            sys.exit(f"Refusing --final: missing figures {gone}")
    OUT.mkdir(parents=True, exist_ok=True)
    words = sum(len(s["narration"].split()) for s in VT.SCENES)
    lines, t = [], 0.0
    for s in VT.SCENES:
        d = duration(s)
        lines.append(f"{int(t // 60)}:{int(t % 60):02d}  ({d:4.1f}s, {len(s['narration'].split()):3d} words)  {s['id']}")
        t += d
    lines.append(f"TOTAL {int(t // 60)}:{int(t % 60):02d}  ({t:.0f}s, {words} words)")
    (OUT / "timings.txt").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "narration.txt").write_text(
        "\n\n".join(f"[{l.split('  ')[0]}  {s['id']}]\n{s['narration']}" for l, s in zip(lines, VT.SCENES)),
        encoding="utf-8")
    print("\n".join(lines))
    if t > 178:
        sys.exit(f"Video is {t:.0f}s: over the 3:00 limit. Shorten the narration.")
    for cues in (False, True):
        p, _, _ = render(cues)
        print("wrote", p)


if __name__ == "__main__":
    main()
