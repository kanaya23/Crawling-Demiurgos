"""Generate hybrid Classical Engraving + ASCII art plates for DemiUrgos.
Combines authentic Renaissance intaglio etchings from Pinterest with
ASCII rasterization, duotone cobalt/paper grading, and Greek meander motifs.
"""

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont, ImageFilter
import numpy as np

OUTPUT_DIR = Path("static/art/plates_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ASCII_CHARS = " .:-=+*#%@"

def load_font(size: int = 12):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/consola.ttf", size)
    except Exception:
        return ImageFont.load_default()

def create_ascii_overlay(img_gray: Image.Image, char_width: int = 8, char_height: int = 14) -> Image.Image:
    """Renders an ASCII text rasterization of the image as a transparent RGBA layer."""
    w, h = img_gray.size
    cols = w // char_width
    rows = h // char_height
    
    # Downsample to grid of chars
    small = img_gray.resize((cols, rows), Image.Resampling.BILINEAR)
    pixels = np.array(small)
    
    font = load_font(char_height - 2)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    
    for r in range(rows):
        for c in range(cols):
            val = pixels[r, c]
            if val < 25:  # skip near black
                continue
            idx = int((val / 255.0) * (len(ASCII_CHARS) - 1))
            ch = ASCII_CHARS[idx]
            if ch == " ":
                continue
            # Color based on intensity: paper white for highlights, cobalt blue for midtones
            if val > 180:
                color = (230, 230, 250, int(val * 0.85)) # paper white
            else:
                color = (133, 133, 249, int(val * 0.75)) # cobalt blue
            draw.text((c * char_width, r * char_height), ch, font=font, fill=color)
            
    return overlay

def process_plate(
    source_path: Path,
    out_name: str,
    target_size: tuple[int, int] = (640, 480),
    title: str = "",
    subtitle: str = "",
    badge: str = ""
):
    print(f"Processing {source_path.name} -> {out_name}...")
    img = Image.open(source_path).convert("RGB")
    
    # Fit into target size maintaining aspect ratio
    img = ImageOps.fit(img, target_size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    gray = ImageOps.grayscale(img)
    
    # Check if image is predominantly light (black ink on white paper)
    mean_val = np.mean(np.array(gray))
    if mean_val > 120:
        # Invert so ink lines become bright on dark
        gray = ImageOps.invert(gray)
        
    # Boost contrast so dark is pure void and lines pop
    gray = ImageOps.autocontrast(gray, cutoff=2)
    arr = np.array(gray, dtype=np.float32) / 255.0
    
    # Duotone color mapping:
    # Highlights: #e6e6fa (230, 230, 250)
    # Midtones: #8585f9 (133, 133, 249)
    # Background: transparent / deep void
    out_rgba = np.zeros((target_size[1], target_size[0], 4), dtype=np.uint8)
    
    # Linear color blend
    r = (arr * 230).astype(np.uint8)
    g = (arr * 230).astype(np.uint8)
    b = (arr * 250).astype(np.uint8)
    
    # For midtones, add a slight cobalt shift
    cobalt_mask = (arr > 0.15) & (arr < 0.75)
    r[cobalt_mask] = (r[cobalt_mask] * 0.65).astype(np.uint8)
    g[cobalt_mask] = (g[cobalt_mask] * 0.65).astype(np.uint8)
    b[cobalt_mask] = np.clip(b[cobalt_mask] * 1.1, 0, 255).astype(np.uint8)
    
    # Alpha channel: transparent where black, opaque where lines are
    alpha = np.clip(arr * 2.2 * 255, 0, 255).astype(np.uint8)
    
    out_rgba[..., 0] = r
    out_rgba[..., 1] = g
    out_rgba[..., 2] = b
    out_rgba[..., 3] = alpha
    
    base_plate = Image.fromarray(out_rgba, mode="RGBA")
    
    # Generate ASCII overlay
    ascii_layer = create_ascii_overlay(gray, char_width=7, char_height=12)
    
    # Blend base plate with ASCII overlay
    final_img = Image.alpha_composite(base_plate, ascii_layer)
    
    # Add technical ASCII annotations / coordinate frame
    draw = ImageDraw.Draw(final_img)
    font_mono = load_font(11)
    font_small = load_font(9)
    
    w, h = target_size
    
    # Corner ASCII brackets
    draw.text((12, 10), f"┌──[ {title} ]", font=font_mono, fill=(230, 230, 250, 220))
    draw.text((w - 180, 10), f"[ {badge} ]──┐", font=font_mono, fill=(133, 133, 249, 200))
    draw.text((12, h - 24), f"└──[ {subtitle} ]", font=font_mono, fill=(133, 133, 249, 180))
    draw.text((w - 120, h - 24), "DEMIURGOS // 01 ┘", font=font_mono, fill=(230, 230, 250, 200))
    
    # Save transparent plate
    out_file = OUTPUT_DIR / out_name
    final_img.save(out_file, "PNG")
    print(f"Saved: {out_file} ({out_file.stat().st_size} bytes)")
    return out_file

if __name__ == "__main__":
    # Plate 1: Mercurius / Hermes for kggl-Transcriber
    mercurius_src = Path("static/art/classical/pinterest_1_3_886de0ef6a03.jpg")
    if mercurius_src.exists():
        process_plate(
            mercurius_src,
            "plate_kggl_transcriber.png",
            target_size=(640, 400),
            title="HERMES // SPEECH TRANSMISSION",
            subtitle="WHISPER LARGE-V3 · DUAL T4 · 16-BIT",
            badge="01 // AUDIO"
        )
        
    # Plate 2: Radiant Celestial Sunburst / Phaethon for IMGenhancePOP
    celestial_src = Path("static/art/classical/pinterest_1_8_f454762c12f0.jpg")
    if celestial_src.exists():
        process_plate(
            celestial_src,
            "plate_imgenhancepop.png",
            target_size=(640, 400),
            title="HYPIR // SUPER-RESOLUTION",
            subtitle="SPATIAL SHARDING · DIFFUSION PRIOR",
            badge="02 // VISION"
        )
        
    # Plate 3: Antique Arachnid Copperplate
    arachnid_src = Path("static/art/classical/pinterest_1_8_a1884642066a.jpg")
    if arachnid_src.exists():
        process_plate(
            arachnid_src,
            "plate_crawler_specimen.png",
            target_size=(640, 400),
            title="CRAWLER SPECIMEN // ARANEA",
            subtitle="DEMIURGOS WORKSTATION ENGINE",
            badge="SYS // INTAGLIO"
        )
