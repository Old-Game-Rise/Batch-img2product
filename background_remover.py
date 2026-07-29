import os
import glob
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

# ─── Configuration ────────────────────────────────────────────────
INPUT_DIR  = "./Cropped Output"       # Directory containing source images
OUTPUT_DIR = "./Final imagery"      # Directory where .jpg results will be saved
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
# ─────────────────────────────────────────────────────────────────


def load_model():
    """Load BiRefNet model in float32 on the best available device."""
    print(f"Loading BiRefNet on [{DEVICE.upper()}] (float32)...")
    print("(First run will download ~800MB of weights automatically)")
    
    # Official Hugging Face 1-line load
    model = AutoModelForImageSegmentation.from_pretrained(
        'ZhengPeng7/BiRefNet', 
        trust_remote_code=True
    )
    
    # Explicitly force float32 and move to device (as requested)
    model = model.to(DEVICE, dtype=torch.float32)
    model.eval()
    return model


def remove_background(model, image_path):
    """
    Run BiRefNet inference on a single image and return the
    foreground composited onto a solid white background.
    """
    # --- Load & preprocess ---
    orig = Image.open(image_path).convert("RGB")
    w, h = orig.size

    # BiRefNet is trained on 1024x1024 inputs
    transform_image = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], 
                             [0.229, 0.224, 0.225]),
    ])
    
    input_tensor = transform_image(orig).unsqueeze(0).to(DEVICE, dtype=torch.float32)

    # --- Inference ---
    with torch.no_grad():
        # BiRefNet returns a list of predictions; [-1] is the final high-res fused map
        preds = model(input_tensor)[-1].sigmoid().cpu()

    # --- Post-process mask ---
    pred = preds[0].squeeze().numpy()  # Shape: (H, W), values in [0, 1]
    mask = (pred * 255).astype('uint8')
    # Resize mask back to original image dimensions
    mask_pil = Image.fromarray(mask).resize((w, h), Image.Resampling.BILINEAR)

    # --- Composite onto white background ---
    foreground = orig.convert("RGBA")
    white_bg = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    
    foreground.putalpha(mask_pil)
    composite = Image.alpha_composite(white_bg, foreground)

    return composite.convert("RGB")


def main():
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load model once
    model = load_model()

    # Collect all valid image files
    image_paths = sorted([
        p for p in glob.glob(os.path.join(INPUT_DIR, "*"))
        if os.path.splitext(p)[1].lower() in IMG_EXTS
    ])

    if not image_paths:
        print(f"❌ No images found in '{INPUT_DIR}'.")
        print(f"Please create the folder and add some images, then run again.")
        return

    total = len(image_paths)
    print(f"✅ Found {total} image(s). Processing...\n")

    for i, path in enumerate(image_paths, 1):
        # Keep original name, force .jpg extension
        filename = os.path.splitext(os.path.basename(path))[0] + ".jpg"
        out_path = os.path.join(OUTPUT_DIR, filename)

        print(f"[{i}/{total}] {os.path.basename(path):<30} → {filename}", end=" ")
        try:
            result = remove_background(model, path)
            result.save(out_path, "JPEG", quality=95)
            print("✓")
        except Exception as e:
            print(f"✗ Error: {e}")

    print(f"\n🎉 Done! Results saved to '{os.path.abspath(OUTPUT_DIR)}'.")


if __name__ == "__main__":
    main()