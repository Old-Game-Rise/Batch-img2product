# Batch-img2product

A web-ready batch product image maker that transforms normal or professional images into optimized, clean, and standardized product photos. This toolset provides a sequential pipeline for tweaking, cropping, background removal, and resizing images in batch.

## 🚀 Features

- **Raw Image Tweaking**: Adjust light, color, and exposure of raw or unprocessed images via a user-friendly GUI.
- **Batch Cropping**: Precisely crop images to desired dimensions using an interactive Tkinter interface.
- **Background Removal**: Automatically remove existing backgrounds and replace them with a clean white background, perfect for e-commerce and product catalogs.
- **Optimized Resizing**: Resize images to web-ready dimensions and compress them into low-space JPEG formats without significant quality loss.

## 🔄 Recommended Workflow

For the best results, run the scripts in the following order:

1. **`raw_tkinter.py`**  
   *(Optional but recommended)* Use this if your images are raw or need light/color tweaking. Opens a GUI to adjust brightness, contrast, and color balance before further processing.

2. **`cropper_tkinter.py`**  
   Crop images to a consistent aspect ratio or specific dimensions using an interactive GUI.

3. **`background_remover.py`**  
   Removes the existing background and adds a clean, solid white background.

4. **`resizer.py`**  
   Resizes the processed images to target dimensions and exports them as highly optimized, low-space JPEG files ready for web deployment.

## 📦 Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Old-Game-Rise/Batch-img2product.git
   cd Batch-img2product
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   > **Note for Linux Users:** Tkinter is part of the standard Python library, but some Linux distributions require you to install it separately via your system package manager:
   > - Ubuntu/Debian: `sudo apt-get install python3-tk`
   > - Fedora: `sudo dnf install python3-tkinter`
   > - Arch Linux: `sudo pacman -S tk`

## 🛠️ Usage

Navigate to the project directory and run the scripts sequentially based on your needs:

```bash
# Step 1: Light/Color Tweaking (If needed)
python raw_tkinter.py

# Step 2: Crop Images
python cropper_tkinter.py

# Step 3: Remove Background & Add White Background
python background_remover.py

# Step 4: Resize and Compress to JPEG
python resizer.py
```

*💡 Tip: Ensure you have an `input` folder (or the directory specified within each script) containing your source images before running each step.*

## 📋 Dependencies

This project relies on the following core libraries (see `requirements.txt` for exact versions):
- **Pillow**: For general image manipulation, format conversion, and Tkinter image compatibility.
- **rembg**: For AI-powered, high-quality background removal.
- **onnxruntime**: The inference engine backend required by `rembg`.
- **numpy**: For numerical operations during image array processing.
- **opencv-python**: *(Optional but recommended)* For advanced image reading/writing and processing tasks.

## 📄 License

This project is open-source. Feel free to modify, distribute, and use it for your personal or commercial projects.
```

---

### 📦 `requirements.txt`

```text
# Core image processing library
Pillow>=10.0.0

# AI-powered background removal
rembg>=2.0.50
onnxruntime>=1.15.0

# Numerical operations for image arrays
numpy>=1.24.0

# Advanced computer vision operations (optional but recommended for robustness)
opencv-python>=4.8.0
```

### 💡 Why these dependencies?
- **`Pillow`** is essential for any Tkinter-based image script (to render images in the GUI) and for the final JPEG compression in `resizer.py`.
- **`rembg`** + **`onnxruntime`** is the industry standard for lightweight, scriptable background removal in Python. It handles the heavy lifting of isolating the product.
- **`numpy`** and **`opencv-python`** are included because batch image processing scripts often rely on them for fast array manipulations, even if the primary logic uses Pillow.
