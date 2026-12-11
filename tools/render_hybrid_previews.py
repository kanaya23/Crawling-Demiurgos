"""Render preview of hybrid plates on actual dark website ground."""

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont
import numpy as np

OUTPUT_DIR = Path("static/art/plates_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ASCII_RAMP = " .:-=+*#%@"

def get_font(size: int = 11):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/consola.ttf", size)
    except Exception:
        return ImageFont.load_default()

def clean_alpha_from_paper(img_gray: Image.Image, floor: float = 40.0) -> np.ndarray:
    """Invert black ink on paper and eliminate paper texture noise from alpha."""
    inv = ImageOps.invert(img_gray)
    arr = np.array(inv, dtype=np.float32)
    # Floor out background paper tone
    cleaned = np.clip((arr - floor) / (255.0 - floor) * 255.0, 0, 255)
    # Boost contrast of real lines
    cleaned = np.power(cleaned / 255.0, 0.95) * 255.0
    return np.clip(cleaned, 0, 255).astype(np.uint8)

def render_hybrid_engraving(
    src_path: Path,
    out_name: str,
    target_size: tuple[int, int] = (600, 360),
    title: str = "",
    subtitle: str = "",
    system_code: str = "",
    add_ascii_scanline: bool = True
):
    src = Image.open(src_path).convert("RGB")
    # Fit into target canvas
    src = ImageOps.fit(src, target_size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.45))
    gray = ImageOps.grayscale(src)
    
    alpha = clean_alpha_from_paper(gray, floor=35.0)
    w, h = target_size
    
    # Create RGBA layer for engraving ink
    ink_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    alpha_norm = alpha.astype(np.float32) / 255.0
    
    # Duotone palette: Cobalt Blue shadows (#1b3bff) to stark Paper White highlights (#f0f0ff)
    r = (alpha_norm * 240).astype(np.uint8)
    g = (alpha_norm * 240).astype(np.uint8)
    b = np.clip(alpha_norm * 255 + (1.0 - alpha_norm) * 40, 0, 255).astype(np.uint8)
    
    # Midtone tinting
    midtone = (alpha_norm > 0.2) & (alpha_norm < 0.75)
    r[midtone] = (r[midtone] * 0.7).astype(np.uint8)
    g[midtone] = (g[midtone] * 0.75).astype(np.uint8)
    b[midtone] = np.clip(b[midtone] * 1.15, 0, 255).astype(np.uint8)
    
    ink_rgba[..., 0] = r
    ink_rgba[..., 1] = g
    ink_rgba[..., 2] = b
    ink_rgba[..., 3] = alpha
    
    engraving_img = Image.fromarray(ink_rgba, mode="RGBA")
    
    # Create ASCII art accent layer
    ascii_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw_ascii = ImageDraw.Draw(ascii_layer)
    font_mono = get_font(10)
    
    if add_ascii_scanline:
        # Subtle ASCII scanline sampling across grid
        char_w, char_h = 7, 12
        cols = w // char_w
        rows = h // char_h
        small = gray.resize((cols, rows), Image.Resampling.BILINEAR)
        small_inv = clean_alpha_from_paper(small, floor=35.0)
        
        for row in range(rows):
            for col in range(cols):
                val = small_inv[row, col]
                if val < 45:
                    continue
                # Pick character from ASCII ramp
                idx = int((val / 255.0) * (len(ASCII_RAMP) - 1))
                ch = ASCII_RAMP[idx]
                if ch in (" ", "."):
                    continue
                # 30% opacity ghost ASCII overlay directly registered to the engraving
                alpha_ch = int(val * 0.35)
                draw_ascii.text((col * char_w, row * char_h), ch, font=font_mono, fill=(133, 133, 249, alpha_ch))
                
    # Combine engraving with ASCII
    composite = Image.alpha_composite(engraving_img, ascii_layer)
    draw = ImageDraw.Draw(composite)
    
    # Typographic framing & classical ASCII brackets
    draw.text((16, 12), f"┌─[ {title} ]", font=get_font(11), fill=(240, 240, 255, 230))
    draw.text((w - 180, 12), f"[ {system_code} ]─┐", font=get_font(11), fill=(133, 133, 249, 210))
    
    # Bottom metadata rail
    draw.text((16, h - 26), f"└─[ {subtitle} ]", font=get_font(10), fill=(133, 133, 249, 190))
    draw.text((w - 140, h - 26), "AEGIS // PLATE ┘", font=get_font(10), fill=(240, 240, 255, 210))
    
    # Save transparent PNG
    out_path = OUTPUT_DIR / out_name
    composite.save(out_path, "PNG")
    
    # Also save a preview on website dark background (#06061a) to inspect exact contrast
    dark_bg = Image.new("RGBA", (w, h), (6, 6, 26, 255))
    preview = Image.alpha_composite(dark_bg, composite)
    preview.save(OUTPUT_DIR / f"preview_{out_name}", "PNG")
    print(f"Generated {out_name} and preview_{out_name}")

if __name__ == "__main__":
    # 1. Mercurius Hermes classical woodcut for kggl-Transcriber
    render_hybrid_engraving(
        Path("static/art/classical/pinterest_1_3_886de0ef6a03.jpg"),
        "tool_transcriber_hermes.png",
        target_size=(600, 340),
        title="MERCVRIVS // SPEECH SYNTHESIS & RECOGNITION",
        subtitle="WHISPER LARGE-V3 · MIDPOINT SPLIT · DUAL T4",
        system_code="01 // AUDIO INTAGLIO"
    )
    
    # 2. Celestial Radiant Sunburst / Classical Orbit for IMGenhancePOP
    render_hybrid_engraving(
        Path("static/art/classical/pinterest_1_8_f454762c12f0.jpg"),
        "tool_imgenhancepop_sol.png",
        target_size=(600, 340),
        title="SOL RADIANS // 4X HYPIR SUPER-RESOLUTION",
        subtitle="DIFFUSION SCORE PRIOR · SPATIAL SHARDING",
        system_code="02 // VISION INTAGLIO"
    )
    
    # 3. Classical Arachnid / Crawler Specimen
    render_hybrid_engraving(
        Path("static/art/classical/pinterest_1_8_a1884642066a.jpg"),
        "crawler_classical_arachnid.png",
        target_size=(600, 340),
        title="ARANEA // SYSTEM SPECIMEN NO. 44",
        subtitle="DEMIURGOS ARCHIVAL INTAGLIO ETCHING",
        system_code="00 // CRAWLER ENGINE"
    )
