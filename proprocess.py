from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm


CATEGORY_NAME = "safety_helmet"

INPUT_DIR = Path("data") / CATEGORY_NAME / "images"
OUTPUT_DIR = Path("data") / CATEGORY_NAME / "processed"

MAX_SIDE = 1024
FILL_COLOR = (255, 255, 255)


def resize_keep_ratio(image, max_side):
    width, height = image.size
    current_max_side = max(width, height)

    if current_max_side <= max_side:
        return image

    scale = max_side / current_max_side
    new_width = int(width * scale)
    new_height = int(height * scale)

    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def pad_to_square(image, fill_color=(255, 255, 255)):
    width, height = image.size

    if width == height:
        return image

    max_side = max(width, height)
    square_image = Image.new("RGB", (max_side, max_side), fill_color)

    left = (max_side - width) // 2
    top = (max_side - height) // 2

    square_image.paste(image, (left, top))
    return square_image


def process_image(image_path, output_path):
    image = Image.open(image_path)
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image = resize_keep_ratio(image, MAX_SIDE)
    image = pad_to_square(image, FILL_COLOR)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="JPEG", quality=95)


def get_image_paths():
    image_paths = []

    for ext in ["*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"]:
        image_paths.extend(INPUT_DIR.glob(ext))

    return sorted(image_paths, key=lambda p: str(p))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = get_image_paths()

    for image_path in tqdm(image_paths, desc="processing images"):
        output_name = image_path.stem + ".jpg"
        output_path = OUTPUT_DIR / output_name

        try:
            process_image(image_path, output_path)
        except Exception as e:
            print(f"Failed to process {image_path}: {repr(e)}")

    print(f"Processed images saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()