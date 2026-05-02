import os
import shutil
import json
import random
import argparse
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
import google.generativeai as genai
import numpy as np
from dotenv import load_dotenv
load_dotenv()

# Define core directories
BASE_DIR = Path(__file__).parent.absolute()
INBOX_DIR = BASE_DIR / "inbox"
PROCESSING_DIR = BASE_DIR / "processing"
ERRORS_DIR = PROCESSING_DIR / "errors"
OUTPUT_DIR = BASE_DIR / "output"
ASSETS_DIR = BASE_DIR / "assets"

# --- Gemini API Configuration ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
 # Replace with your actual Gemini API key

# --- Brand Configuration ---
LOGO_PATH = Path(r"C:\Users\Aikansh\Desktop\Navgya_logo_Removed_BG.png")
BRAND_BG_COLOR = (245, 235, 220)   # Warm cream background
BRAND_TEXT_COLOR = (74, 42, 18)    # Deep brown for tagline
BRAND_TAGLINE = "@navgyaofficial"

# Schema allowed values
ALLOWED_CONTENT_TYPES = ["Product Showcase", "Styling", "Festive", "BTS"]

ENGAGEMENT_TEMPLATES = [
    "Which color would you pick? Tell us in the comments! 👇",
    "Tag a friend who loves ethnic wear! 🧡",
    "What occasion do you wear your kurti to most? 🌸",
    "Drop a 🧡 if you love handblock prints!",
    "This or That? Let us know your favorite style below! ✨",
    "Describe this look using only emojis! 😍"
]

# Hardcoded prompt template
PROMPT_TEMPLATE = """Act as an Instagram Social Media Manager for 'Navgya', an Indian ethnic wear brand from Indore selling handcrafted kurtis, suits, and gowns (S to 5XL). Our aesthetic uses pure cotton, block printing, Kantha, and Zardozi.

Analyze this image and extract metadata and generate an engaging Instagram caption.

CRITICAL INSTRUCTION: You MUST return ONLY a raw JSON object. Do not wrap it in markdown block quotes (```json). Do not output any thinking or introductory text. The JSON must exactly follow this schema:

{
  "product_type": "string (e.g. Kurti, Gown, Salwar Suit)",
  "color": "string (primary color palette)",
  "fabric": "string (e.g. Pure Cotton)",
  "work": "string (e.g. Hand block printing, Zardozi)",
  "occasion": "string (e.g. Casual Day, Wedding)",
  "content_type": "string (MUST BE EXACTLY ONE OF: 'Product Showcase', 'Styling', 'Festive', 'BTS')",
  "caption": "string (Engaging Instagram caption)",
  "hashtags": ["string", "string", "string"]
}
"""

def init_directories():
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSING_DIR.mkdir(parents=True, exist_ok=True)
    ERRORS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def get_next_img_id() -> int:
    existing_files = list(INBOX_DIR.glob("img_*.jpg")) + list(PROCESSING_DIR.glob("img_*.jpg"))
    max_id = 0
    for f in existing_files:
        try:
            number = int(f.stem.split('_')[1])
            max_id = max(max_id, number)
        except (IndexError, ValueError):
            pass
    return max_id + 1

def prepare():
    print("Starting PREPARE stage...")
    init_directories()
    
    valid_extensions = ('.jpg', '.jpeg', '.png')
    inbox_files = [f for f in INBOX_DIR.iterdir() if f.is_file() and f.suffix.lower() in valid_extensions]
    
    if not inbox_files:
        print("Inbox is empty. Please add images to the 'inbox' directory.")
        return

    current_id = get_next_img_id()
    
    for file_path in inbox_files:
        new_name = f"img_{current_id:03d}.jpg"
        prompt_name = f"img_{current_id:03d}.prompt.txt"
        
        target_img_path = PROCESSING_DIR / new_name
        target_prompt_path = PROCESSING_DIR / prompt_name
        
        try:
            with Image.open(file_path) as img:
                if img.mode in ("RGBA", "P"):
                    img = img.convert("RGB")
                img.save(target_img_path, "JPEG", quality=95)
            file_path.unlink()
        except Exception as e:
            print(f"Error processing image {file_path.name}: {e}")
            continue
            
        with open(target_prompt_path, 'w', encoding='utf-8') as f:
            f.write(PROMPT_TEMPLATE)
            
        print(f"Prepared: {file_path.name} -> {new_name}")
        current_id += 1
        
    print(f"Prepare stage complete. {len(inbox_files)} files are waiting in the 'processing' directory.")

def validate_json(data: dict) -> bool:
    required_keys = ['product_type', 'color', 'fabric', 'work', 'occasion', 'content_type', 'caption', 'hashtags']
    for key in required_keys:
        if key not in data:
            return False
    if not isinstance(data.get('hashtags'), list):
        return False
    if data.get('content_type') not in ALLOWED_CONTENT_TYPES:
        return False
    return True

def _create_gradient_canvas(width: int, height: int) -> Image.Image:
    """
    Creates a vertical gradient canvas from warm cream (top) to soft gold (bottom).
    Uses line drawing for performance instead of per-pixel operations.
    """
    top_color = (245, 235, 220)    # Warm cream
    bottom_color = (210, 175, 100) # Soft gold
    canvas = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(canvas)
    for y in range(height):
        ratio = y / max(height - 1, 1)
        r = int(top_color[0] + (bottom_color[0] - top_color[0]) * ratio)
        g = int(top_color[1] + (bottom_color[1] - top_color[1]) * ratio)
        b = int(top_color[2] + (bottom_color[2] - top_color[2]) * ratio)
        draw.line([(0, y), (width - 1, y)], fill=(r, g, b))
    return canvas


def create_blend_mask(w, h, fade_left, fade_right, fade_top, fade_bottom):
    """Creates a smooth linear gradient mask for edge blending."""
    mask = np.ones((h, w), dtype=np.float32)

    # Left fade - linear gradient from 0 to 1
    for x in range(fade_left):
        mask[:, x] = np.minimum(mask[:, x], x / fade_left)

    # Right fade - linear gradient from 1 to 0
    for x in range(fade_right):
        mask[:, w - 1 - x] = np.minimum(mask[:, w - 1 - x], x / fade_right)

    # Top fade - linear gradient from 0 to 1
    for y in range(fade_top):
        mask[y, :] = np.minimum(mask[y, :], y / fade_top)

    # Bottom fade - linear gradient from 1 to 0
    for y in range(fade_bottom):
        mask[h - 1 - y, :] = np.minimum(mask[h - 1 - y, :], y / fade_bottom)

    # Convert to 0-255 uint8
    return (mask * 255).astype(np.uint8)


# --- Fixed Instagram dimensions ---
CANVAS_W = 1080
CANVAS_H = 1350

# --- Inner gold line boundary (unchanged) ---
BORDER_INSET = 14   # px from outer canvas edge
BORDER_WIDTH = 3    # px thick
BORDER_COLOR = (196, 160, 80)  # Gold accent

# The inner edge of the gold line
INNER_EDGE_TOP = BORDER_INSET + BORDER_WIDTH       # 17
INNER_EDGE_BOTTOM = CANVAS_H - BORDER_INSET - BORDER_WIDTH  # 1333
INNER_EDGE_LEFT = BORDER_INSET + BORDER_WIDTH      # 17
INNER_EDGE_RIGHT = CANVAS_W - BORDER_INSET - BORDER_WIDTH   # 1063

# --- Left/Right margins (matches Tuesday_Styling reference exactly) ---
SIDE_GAP = 8  # px between inner gold line and photo on left/right

# Top/bottom gap stays tighter to maximize vertical photo space
TOP_BOTTOM_GAP = 8  # px between inner gold line and logo/tagline zones

# --- Layout zones (vertical) ---
# Top zone: enlarged to fit doubled logo
TOP_ZONE_TOP = INNER_EDGE_TOP + TOP_BOTTOM_GAP           # 25
TOP_ZONE_HEIGHT = 300  # Fixed height for logo area (enlarged for 2x logo)
TOP_ZONE_BOTTOM = TOP_ZONE_TOP + TOP_ZONE_HEIGHT          # 325

# Bottom zone: for tagline (unchanged)
BOTTOM_ZONE_BOTTOM = INNER_EDGE_BOTTOM - TOP_BOTTOM_GAP  # 1325
BOTTOM_ZONE_HEIGHT = 60  # Fixed height for tagline area
BOTTOM_ZONE_TOP = BOTTOM_ZONE_BOTTOM - BOTTOM_ZONE_HEIGHT # 1265

# Photo area: everything between top zone and bottom zone
PHOTO_AREA_TOP = TOP_ZONE_BOTTOM
PHOTO_AREA_BOTTOM = BOTTOM_ZONE_TOP
PHOTO_AREA_LEFT = INNER_EDGE_LEFT + SIDE_GAP              # 25
PHOTO_AREA_RIGHT = INNER_EDGE_RIGHT - SIDE_GAP            # 1055

MAX_PHOTO_W = PHOTO_AREA_RIGHT - PHOTO_AREA_LEFT
MAX_PHOTO_H = PHOTO_AREA_BOTTOM - PHOTO_AREA_TOP

# --- Tagline font config (unchanged) ---
TAGLINE_FONT_SIZE = int(CANVAS_H * 0.0185)  # 24-25px

def load_asset(filename: str):
    """Safely loads a transparent PNG asset. Returns None if not found."""
    asset_path = ASSETS_DIR / filename
    if not asset_path.exists():
        print(f"[WARNING] Asset not found: {filename} — skipping.")
        return None
    try:
        img = Image.open(asset_path).convert("RGBA")
        return img
    except Exception as e:
        print(f"[WARNING] Could not load asset {filename}: {e}")
        return None

def apply_product_template(photo, canvas, draw):
    # --- Decorative gold line border (unchanged) ---
    draw.rectangle(
        [BORDER_INSET, BORDER_INSET, CANVAS_W - BORDER_INSET - 1, CANVAS_H - BORDER_INSET - 1],
        outline=BORDER_COLOR,
        width=BORDER_WIDTH
    )

    # --- Immersive edge blending (asymmetric linear gradient mask) ---
    new_photo_w, new_photo_h = photo.size
    mask_array = create_blend_mask(
        new_photo_w, new_photo_h,
        fade_left=60,
        fade_right=60,
        fade_top=70,
        fade_bottom=40
    )
    mask = Image.fromarray(mask_array, mode="L")

    # Step 2: Convert photo to RGBA and apply the gradient mask as alpha
    photo = photo.convert("RGBA")
    photo.putalpha(mask)

    # Step 3: Composite photo onto canvas using alpha (edges blend into gradient)
    photo_x = (CANVAS_W - new_photo_w) // 2
    photo_y = PHOTO_AREA_TOP + (MAX_PHOTO_H - new_photo_h) // 2
    canvas.paste(photo, (photo_x, photo_y), photo)

    # --- Logo: doubled size, centered ---
    if LOGO_PATH.exists():
        with Image.open(LOGO_PATH) as logo:
            if logo.mode != "RGBA":
                logo = logo.convert("RGBA")

            logo_w, logo_h = logo.size

            # Logo height = 88% of 300px zone = ~264px (doubled from previous 132px)
            target_logo_h = int(TOP_ZONE_HEIGHT * 0.88)
            scale_logo = target_logo_h / logo_h
            target_logo_w = int(logo_w * scale_logo)

            logo = logo.resize((target_logo_w, target_logo_h), Image.Resampling.LANCZOS)

            # Center logo horizontally on canvas
            logo_x = (CANVAS_W - target_logo_w) // 2
            # Center logo vertically within the top zone (equal space above and below)
            logo_y = TOP_ZONE_TOP + (TOP_ZONE_HEIGHT - target_logo_h) // 2

            canvas.paste(logo, (logo_x, logo_y), logo)
    else:
        print(f"[WARNING] Logo not found at {LOGO_PATH}. Skipping logo placement.")

    # --- Tagline - sleek non-bold serif, default spacing (unchanged) ---
    tagline_font = None
    font_candidates = [
        "georgia.ttf", "Georgia.ttf",
        "pala.ttf", "Palatino Linotype.ttf",
        "palai.ttf",
        "times.ttf", "Times New Roman.ttf", "timesnewroman.ttf",
    ]
    for font_name in font_candidates:
        try:
            tagline_font = ImageFont.truetype(font_name, size=TAGLINE_FONT_SIZE)
            break
        except (OSError, IOError):
            continue
    if tagline_font is None:
        tagline_font = ImageFont.load_default()

    tagline_text = BRAND_TAGLINE

    text_bbox = draw.textbbox((0, 0), tagline_text, font=tagline_font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]

    text_x = (CANVAS_W - text_w) // 2
    text_y = BOTTOM_ZONE_TOP + (BOTTOM_ZONE_HEIGHT - text_h) // 2

    draw.text((text_x, text_y), tagline_text, fill=BRAND_TEXT_COLOR, font=tagline_font)

def apply_styling_template(photo, canvas, draw, json_data):
    # --- Start with the full Product Showcase base (border, photo, logo, tagline) ---
    apply_product_template(photo, canvas, draw)

    # --- Occasion text from JSON ---
    occasion = json_data.get("occasion", "") or "Any Occasion"

    # --- Semi-transparent dark brown strip above the tagline zone ---
    STRIP_HEIGHT = 120
    STRIP_TOP = BOTTOM_ZONE_TOP - STRIP_HEIGHT  # sits just above the tagline zone
    STRIP_COLOR = (74, 42, 18)  # Deep brown matching brand text color
    STRIP_OPACITY = 180

    strip_overlay = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    strip_draw = ImageDraw.Draw(strip_overlay)
    strip_draw.rectangle(
        [INNER_EDGE_LEFT, STRIP_TOP, INNER_EDGE_RIGHT, STRIP_TOP + STRIP_HEIGHT],
        fill=(*STRIP_COLOR, STRIP_OPACITY)
    )
    canvas.paste(Image.alpha_composite(canvas.convert("RGBA"), strip_overlay).convert("RGB"), (0, 0))
    # Refresh draw reference after paste
    draw = ImageDraw.Draw(canvas)

    # --- "Style It For" text (line 1 — smaller, cream, italic if possible) ---
    STYLE_FONT_SIZE = 22
    style_font = None
    italic_candidates = [
        "georgiaz.ttf", "georgiai.ttf", "Georgiaz.ttf", "Georgiai.ttf",
        "palai.ttf", "Palai.ttf",
        "timesi.ttf", "Timesi.ttf",
    ]
    for font_name in italic_candidates:
        try:
            style_font = ImageFont.truetype(font_name, size=STYLE_FONT_SIZE)
            break
        except (OSError, IOError):
            continue
    if style_font is None:
        try:
            style_font = ImageFont.truetype("georgia.ttf", size=STYLE_FONT_SIZE)
        except (OSError, IOError):
            style_font = ImageFont.load_default()

    CREAM_COLOR = (245, 235, 220)
    style_text = "Style It For"
    style_bbox = draw.textbbox((0, 0), style_text, font=style_font)
    style_w = style_bbox[2] - style_bbox[0]
    style_h = style_bbox[3] - style_bbox[1]

    # --- Occasion text (line 2 — larger, gold) ---
    OCCASION_FONT_SIZE = 32
    GOLD_COLOR = (196, 160, 80)
    occasion_font = None
    regular_candidates = [
        "georgia.ttf", "Georgia.ttf",
        "pala.ttf", "Palatino Linotype.ttf",
        "times.ttf", "Times New Roman.ttf",
    ]
    for font_name in regular_candidates:
        try:
            occasion_font = ImageFont.truetype(font_name, size=OCCASION_FONT_SIZE)
            break
        except (OSError, IOError):
            continue
    if occasion_font is None:
        occasion_font = ImageFont.load_default()

    occasion_bbox = draw.textbbox((0, 0), occasion, font=occasion_font)
    occasion_w = occasion_bbox[2] - occasion_bbox[0]
    occasion_h = occasion_bbox[3] - occasion_bbox[1]

    # Center both lines vertically within the strip
    TEXT_GAP = 6  # px between the two lines
    total_text_h = style_h + TEXT_GAP + occasion_h
    text_start_y = STRIP_TOP + (STRIP_HEIGHT - total_text_h) // 2

    style_x = (CANVAS_W - style_w) // 2
    draw.text((style_x, text_start_y), style_text, fill=CREAM_COLOR, font=style_font)

    occasion_x = (CANVAS_W - occasion_w) // 2
    draw.text((occasion_x, text_start_y + style_h + TEXT_GAP), occasion, fill=GOLD_COLOR, font=occasion_font)

    # --- Jhumka assets — staggered left side placement ---
    jhumka = load_asset("jhumka.png")
    if jhumka is not None:
        # Resize both to 360px height
        jhumka_target_h = 360
        scale = jhumka_target_h / jhumka.height
        jhumka_target_w = int(jhumka.width * scale)
        jhumka1 = jhumka.resize((jhumka_target_w, jhumka_target_h), Image.Resampling.LANCZOS)
        jhumka2 = ImageOps.mirror(jhumka1)

        # Jhumka 1 position — higher, slightly more inward
        j1_x = 80 - jhumka_target_w  # right edge at 80px from left
        j1_y = int(CANVAS_H * 0.38) - (jhumka_target_h // 2)

        # Jhumka 2 position — lower, slightly more outward
        j2_x = 60 - jhumka_target_w  # right edge at 60px from left
        j2_y = int(CANVAS_H * 0.58) - (jhumka_target_h // 2)

        canvas.paste(jhumka1, (j1_x, j1_y), jhumka1)
        canvas.paste(jhumka2, (j2_x, j2_y), jhumka2)

        jhumka.close()
        jhumka1.close()
        jhumka2.close()

def apply_festive_template(photo, canvas, draw, json_data):
    apply_product_template(photo, canvas, draw)

def apply_bts_template(photo, canvas, draw):
    apply_product_template(photo, canvas, draw)

def process_and_watermark_image(image_path: Path, content_type: str, json_data: dict):
    """
    Creates a branded canvas around the original photo.
    Final output: exactly 1080 x 1350 px (Instagram 4:5 portrait).
    Layout:
        - Cream-to-gold gradient background
        - Thin decorative gold line border inside the outer edge
        - Navgya logo centered in the top border area (doubled size)
        - Original photo with immersive edge blending into gradient
        - Sleek serif tagline centered in the bottom border area
    """

    try:
        with Image.open(image_path) as photo:
            if photo.mode in ("RGBA", "P"):
                photo = photo.convert("RGB")

            photo_w, photo_h = photo.size

            # Scale photo to fit within the available area (maintain aspect ratio)
            scale_w = MAX_PHOTO_W / photo_w
            scale_h = MAX_PHOTO_H / photo_h
            scale = min(scale_w, scale_h)

            if scale < 1.0:
                new_photo_w = int(photo_w * scale)
                new_photo_h = int(photo_h * scale)
                photo = photo.resize((new_photo_w, new_photo_h), Image.Resampling.LANCZOS)
            else:
                new_photo_w = photo_w
                new_photo_h = photo_h

            # --- Create the gradient canvas ---
            canvas = _create_gradient_canvas(CANVAS_W, CANVAS_H)
            draw = ImageDraw.Draw(canvas)

            if content_type == "Product Showcase":
                apply_product_template(photo, canvas, draw)
            elif content_type == "Styling":
                apply_styling_template(photo, canvas, draw, json_data)
            elif content_type == "Festive":
                apply_festive_template(photo, canvas, draw, json_data)
            elif content_type == "BTS":
                apply_bts_template(photo, canvas, draw)
            else:
                apply_product_template(photo, canvas, draw)

            # Save the final branded image
            canvas.save(image_path, "JPEG", quality=95)

    except Exception as e:
        print(f"Error processing image {image_path.name}: {e}")

def get_slot_path(content_type: str) -> Path:
    """Finds the next available slot for a given string representing content or specific day."""
    week_idx = 1
    
    day_mapping = {
        "Product Showcase": ["Monday_Product_Showcase", "Thursday_Product_Showcase"],
        "Styling": ["Tuesday_Styling"],
        "Festive": ["Friday_Festive"],
        "BTS": ["Saturday_BTS"],
        "Engagement": ["Wednesday_Engagement"]
    }
    
    possible_folders = day_mapping.get(content_type, [])
    
    while True:
        week_folder = OUTPUT_DIR / f"Week_{week_idx}"
        week_folder.mkdir(parents=True, exist_ok=True)
        
        for folder_name in possible_folders:
            slot_dir = week_folder / folder_name
            slot_dir.mkdir(parents=True, exist_ok=True)
            
            # Check if this slot already has a final_image.jpg (or caption.txt for Engagement)
            if content_type == "Engagement":
                if not (slot_dir / "caption.txt").exists():
                    return slot_dir
            else:
                if not (slot_dir / "final_image.jpg").exists():
                    return slot_dir
        
        # If all slots for this type in this week are full, go to next week
        week_idx += 1


def generate_engagement_posts():
    """Generates the Wednesday Engagement posts proactively as needed to keep up with the weeks generated."""
    # Count how many Week folders exist
    existing_weeks = [d for d in OUTPUT_DIR.iterdir() if d.is_dir() and d.name.startswith("Week_")]
    max_week = len(existing_weeks)
    if max_week == 0:
        return # No weeks created yet
        
    for w in range(1, max_week + 1):
        slot_dir = OUTPUT_DIR / f"Week_{w}" / "Wednesday_Engagement"
        slot_dir.mkdir(parents=True, exist_ok=True)
        caption_file = slot_dir / "caption.txt"
        
        if not caption_file.exists():
            template = random.choice(ENGAGEMENT_TEMPLATES)
            with open(caption_file, 'w', encoding='utf-8') as f:
                f.write(f"{template}\n\nNote: No image needed — use a solid color background or brand graphic manually.")
            print(f"Auto-generated Engagement post for Week {w} Wednesday.")


def finalize():
    print("Starting FINALIZE stage...")
    init_directories()
    
    json_files = list(PROCESSING_DIR.glob("img_*.json"))
    if not json_files:
        print("No JSON files found in processing/. Please run prepare and manually create the JSONs.")
        return

    processed_count = 0
    error_count = 0

    for json_path in json_files:
        img_name = json_path.stem + ".jpg"
        img_path = PROCESSING_DIR / img_name
        
        if not img_path.exists():
            print(f"Warning: JSON found but missing corresponding image: {img_name}")
            continue
            
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                # Remove markdown fences if user accidentally copied them
                if content.startswith("```json"): content = content[7:]
                if content.startswith("```"): content = content[3:]
                if content.endswith("```"): content = content[:-3]
                
                data = json.loads(content)
        except json.JSONDecodeError:
            print(f"[ERROR] {json_path.name} contains invalid JSON string. Skipping.")
            shutil.move(str(json_path), str(ERRORS_DIR / json_path.name))
            shutil.move(str(img_path), str(ERRORS_DIR / img_path.name))
            error_count += 1
            continue

        if not validate_json(data):
            print(f"[ERROR] {json_path.name} failed schema validation (missing keys or wrong types). Skipping.")
            shutil.move(str(json_path), str(ERRORS_DIR / json_path.name))
            shutil.move(str(img_path), str(ERRORS_DIR / img_path.name))
            error_count += 1
            continue

        # Valid JSON! Proceed.
        content_type = data['content_type']
        process_and_watermark_image(img_path, content_type, data)
        dest_dir = get_slot_path(content_type)
        
        # Save output image
        final_img = dest_dir / "final_image.jpg"
        shutil.move(str(img_path), str(final_img))
        
        # Save text
        caption_text = f"{data['caption']}\n\n"
        caption_text += " ".join(data['hashtags']) + "\n\n"
        caption_text += "---\nMetadata:\n"
        caption_text += f"Type: {data['product_type']} | Color: {data['color']} | Fabric: {data['fabric']} | Work: {data['work']} | Occasion: {data['occasion']}"
        
        with open(dest_dir / "caption.txt", 'w', encoding='utf-8') as f:
            f.write(caption_text)
            
        # Cleanup JSON and Prompt
        json_path.unlink()
        prompt_path = PROCESSING_DIR / (json_path.stem + ".prompt.txt")
        if prompt_path.exists():
            prompt_path.unlink()
            
        print(f"Success: {img_name} -> {dest_dir.relative_to(BASE_DIR)}")
        processed_count += 1

    # After processing real images, ensure engagement posts are filled
    generate_engagement_posts()
    
    print(f"\nFinalize stage complete. Processed {processed_count} successfully, {error_count} errors moved to processing/errors/")


def process():
    """
    NEW COMMAND: Automates the manual .txt -> .json step.
    Scans processing/ for .jpg files that have a matching .prompt.txt
    but do NOT yet have a .json file. Sends both the image and prompt
    to the Gemini Flash API and saves the validated JSON response.
    """
    print("Starting PROCESS stage...")
    init_directories()

    # Configure Gemini API
    if GEMINI_API_KEY == "YOUR_API_KEY_HERE" or not GEMINI_API_KEY:
        print("[ERROR] GEMINI_API_KEY is not set. Please add your API key at the top of pipeline.py.")
        return

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.5-flash")

    # System instruction to force raw JSON output
    SYSTEM_INSTRUCTION = (
        "You must return only a raw JSON object. "
        "No markdown formatting, no code blocks, no explanation. "
        "Just the JSON."
    )

    # Scan for eligible images: has .jpg + .prompt.txt, but NO .json
    all_images = sorted(PROCESSING_DIR.glob("img_*.jpg"))
    eligible = []

    for img_path in all_images:
        stem = img_path.stem  # e.g. "img_004"
        prompt_path = PROCESSING_DIR / f"{stem}.prompt.txt"
        json_path = PROCESSING_DIR / f"{stem}.json"

        # Skip if .json already exists (manual override protection)
        if json_path.exists():
            print(f"[SKIP] {stem}.json already exists - skipping.")
            continue

        # Skip if no prompt file
        if not prompt_path.exists():
            print(f"[SKIP] {stem}.prompt.txt not found - skipping {img_path.name}.")
            continue

        eligible.append((img_path, prompt_path))

    if not eligible:
        print("No eligible images found. Either all already have .json files, or no .prompt.txt files exist.")
        return

    print(f"Found {len(eligible)} image(s) to process.\n")

    success_count = 0
    error_count = 0

    for idx, (img_path, prompt_path) in enumerate(eligible):
        stem = img_path.stem
        json_path = PROCESSING_DIR / f"{stem}.json"

        print(f"[{idx + 1}/{len(eligible)}] Processing {img_path.name}...")

        img_for_api = None
        try:
            # Read the prompt text
            with open(prompt_path, 'r', encoding='utf-8') as f:
                prompt_text = f.read().strip()

            # Load the image for the multimodal API call
            img_for_api = Image.open(img_path)

            # Send multimodal request: image + prompt + system instruction
            full_prompt = SYSTEM_INSTRUCTION + "\n\n" + prompt_text
            response = model.generate_content([full_prompt, img_for_api])

            # Close the image after sending
            img_for_api.close()
            img_for_api = None

            # Extract the response text
            response_text = response.text.strip()

            # Clean up any accidental markdown fences from the response
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            response_text = response_text.strip()

            # Parse the JSON
            data = json.loads(response_text)

        except json.JSONDecodeError as e:
            print(f"  [ERROR] Gemini returned invalid JSON for {stem}: {e}")
            if img_for_api:
                img_for_api.close()
            shutil.move(str(img_path), str(ERRORS_DIR / img_path.name))
            shutil.move(str(prompt_path), str(ERRORS_DIR / prompt_path.name))
            error_count += 1
            if idx < len(eligible) - 1:
                time.sleep(4)
            continue

        except Exception as e:
            print(f"  [ERROR] API call failed for {stem}: {e}")
            if img_for_api:
                img_for_api.close()
            shutil.move(str(img_path), str(ERRORS_DIR / img_path.name))
            shutil.move(str(prompt_path), str(ERRORS_DIR / prompt_path.name))
            error_count += 1
            if idx < len(eligible) - 1:
                time.sleep(4)
            continue

        # Validate the JSON against the existing schema
        if not validate_json(data):
            print(f"  [ERROR] {stem} - JSON failed schema validation. Moving to errors/.")
            shutil.move(str(img_path), str(ERRORS_DIR / img_path.name))
            shutil.move(str(prompt_path), str(ERRORS_DIR / prompt_path.name))

            # Also save the bad JSON for debugging
            bad_json_path = ERRORS_DIR / f"{stem}.json"
            with open(bad_json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)

            error_count += 1
            if idx < len(eligible) - 1:
                time.sleep(4)
            continue

        # Valid! Save the JSON
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

        print(f"  [OK] Saved {stem}.json")
        success_count += 1

        # Delay between API calls to respect free tier rate limits (skip after last)
        if idx < len(eligible) - 1:
            print(f"  Waiting 4 seconds before next request...")
            time.sleep(4)

    # Summary
    print(f"\n{'='*50}")
    print(f"PROCESS stage complete.")
    print(f"  Succeeded: {success_count}")
    print(f"  Failed:    {error_count}")
    print(f"  Total:     {len(eligible)}")
    print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description="Navgya Pipeline Prototype")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    parser_prep = subparsers.add_parser("prepare", help="Process inbox images to generate prompts")
    parser_proc = subparsers.add_parser("process", help="Auto-generate JSON metadata via Gemini Flash API")
    parser_fin = subparsers.add_parser("finalize", help="Process AI output JSONs and format final weekly schedule")
    
    args = parser.parse_args()
    
    if args.command == "prepare":
        prepare()
    elif args.command == "process":
        process()
    elif args.command == "finalize":
        finalize()

if __name__ == "__main__":
    main()
