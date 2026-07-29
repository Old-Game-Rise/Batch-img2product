"""
Batch Image Cropper - Tkinter GUI (Multi-threaded + Out-of-Bounds Padding)
==========================================================================
• Load a folder of images and crop them one-by-one visually.
• Default crop ratio is 1:1 (toggle-able).
• CAN DRAW OUTSIDE IMAGE: Dragging outside the image adds black padding 
  pixels to match your crop size (standard PIL RGB behavior).
• Each cropped image is saved with its ORIGINAL filename to an output folder.
• Multi-threaded saving for max speed & zero UI lag.
• Keyboard shortcuts: A/D = Prev/Next, C = Crop & Save, Q = Quit
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import os
import math
from concurrent.futures import ThreadPoolExecutor

SUPPORTED_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff", ".webp")


class ImageCropperApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Batch Image Cropper (Multi-threaded)")
        self.root.geometry("1100x780")
        self.root.minsize(800, 600)

        # ── Max Threading Setup ──────────────────────────────────
        max_workers = os.cpu_count() or 4
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

        # ── State ──────────────────────────────────────────────
        self.image_paths: list[str] = []
        self.current_index: int = 0
        self.original_image: Image.Image | None = None
        self.display_image: Image.Image | None = None
        self.tk_image = None  # prevent GC

        # Scaling info
        self.scale_factor: float = 1.0
        self.offset_x: int = 0
        self.offset_y: int = 0

        # Crop rectangle in **canvas** coordinates
        self.crop_rect_id = None
        self.ghost_rect_id = None
        self.drag_start: tuple[int, int] | None = None
        self.crop_box_display: list[int] | None = None  # [x1,y1,x2,y2] on canvas
        self.crop_box_orig: list[int] | None = None     # [x1,y1,x2,y2] on original (can be negative!)

        # Track which images are done
        self.cropped_set: set[int] = set()

        # Aspect ratio lock
        self.aspect_locked = tk.BooleanVar(value=True)
        self.aspect_ratio = tk.StringVar(value="1:1")

        # Directories
        self.input_dir = tk.StringVar()
        self.output_dir = tk.StringVar()

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)

    def _on_closing(self):
        self.executor.shutdown(wait=False)
        self.root.destroy()

    # =================================================================
    #  UI Construction
    # =================================================================
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill=tk.X)

        ttk.Label(top, text="Input:").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.input_dir, width=40).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Browse…", command=self._browse_input).pack(side=tk.LEFT)

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Label(top, text="Output:").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.output_dir, width=40).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Browse…", command=self._browse_output).pack(side=tk.LEFT)

        self.canvas = tk.Canvas(self.root, bg="#2b2b2b", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=6, pady=(4, 0))

        self.canvas.bind("<ButtonPress-1>",   self._on_press)
        self.canvas.bind("<B1-Motion>",       self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Configure>",       self._on_canvas_resize)

        bot = ttk.Frame(self.root, padding=6)
        bot.pack(fill=tk.X)

        nav = ttk.Frame(bot)
        nav.pack(side=tk.LEFT)
        ttk.Button(nav, text="◀ Prev  (A)", command=self._prev_image, width=14).pack(side=tk.LEFT, padx=2)
        ttk.Button(nav, text="Next  (D) ▶", command=self._next_image, width=14).pack(side=tk.LEFT, padx=2)

        self.info_var = tk.StringVar(value="Select an input folder to begin.")
        ttk.Label(bot, textvariable=self.info_var, font=("Segoe UI", 10)).pack(side=tk.LEFT, expand=True)

        right = ttk.Frame(bot)
        right.pack(side=tk.RIGHT)

        ttk.Checkbutton(right, text="Lock Ratio", variable=self.aspect_locked).pack(side=tk.LEFT, padx=4)
        ttk.Entry(right, textvariable=self.aspect_ratio, width=5).pack(side=tk.LEFT, padx=2)
        ttk.Button(right, text="✂ Crop & Save  (C)", command=self._crop_and_save).pack(side=tk.LEFT, padx=4)
        ttk.Button(right, text="Reset", command=self._reset_crop).pack(side=tk.LEFT, padx=2)

        self.progress = ttk.Progressbar(self.root, mode="determinate")
        self.progress.pack(fill=tk.X, padx=6, pady=(0, 4))

        self.root.bind("a", lambda e: self._prev_image())
        self.root.bind("d", lambda e: self._next_image())
        self.root.bind("c", lambda e: self._crop_and_save())
        self.root.bind("q", lambda e: self._on_closing())
        self.root.bind("<Left>",  lambda e: self._prev_image())
        self.root.bind("<Right>", lambda e: self._next_image())

    # =================================================================
    #  Directory browsing & Loading
    # =================================================================
    def _browse_input(self):
        d = filedialog.askdirectory(title="Select INPUT image folder")
        if not d: return
        self.input_dir.set(d)
        if not self.output_dir.get():
            self.output_dir.set(d + "_cropped")
        self._load_images()

    def _browse_output(self):
        d = filedialog.askdirectory(title="Select OUTPUT folder")
        if d: self.output_dir.set(d)

    def _load_images(self):
        folder = self.input_dir.get()
        if not folder or not os.path.isdir(folder):
            messagebox.showwarning("Warning", "Please select a valid input folder.")
            return

        self.image_paths = sorted(
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith(SUPPORTED_EXT)
        )

        if not self.image_paths:
            messagebox.showinfo("Info", "No supported images found in folder.")
            return

        self.current_index = 0
        self.cropped_set.clear()
        self.progress["maximum"] = len(self.image_paths)
        self.progress["value"] = 0
        self._show_current_image()

    # =================================================================
    #  Display current image
    # =================================================================
    def _show_current_image(self):
        if not self.image_paths: return
        path = self.image_paths[self.current_index]
        # Convert to RGB ensures out-of-bounds padding is black (standard)
        self.original_image = Image.open(path).convert("RGB")

        self.crop_box_display = None
        self.crop_box_orig = None
        if self.crop_rect_id:
            self.canvas.delete(self.crop_rect_id)
            self.crop_rect_id = None
        if self.ghost_rect_id:
            self.canvas.delete(self.ghost_rect_id)
            self.ghost_rect_id = None

        self._fit_image_to_canvas()
        self._update_info()

    def _fit_image_to_canvas(self):
        if self.original_image is None: return
        self.canvas.update_idletasks()
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2: return

        iw, ih = self.original_image.size
        scale = min(cw / iw, ch / ih)
        nw, nh = int(iw * scale), int(ih * scale)

        self.display_image = self.original_image.resize((nw, nh), Image.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(self.display_image)

        self.canvas.delete("all")
        self.crop_rect_id = None
        self.ghost_rect_id = None
        self.crop_box_display = None

        self.offset_x = (cw - nw) // 2
        self.offset_y = (ch - nh) // 2

        self.canvas.create_image(self.offset_x, self.offset_y, anchor=tk.NW,
                                 image=self.tk_image, tags="img")
        self.scale_factor = scale

        if self.crop_box_display:
            self._draw_crop_rect()

    def _on_canvas_resize(self, event):
        if self.original_image:
            self._fit_image_to_canvas()

    # =================================================================
    #  Crop rectangle drawing (NO IMAGE BOUNDARY CLAMPING)
    # =================================================================
    def _get_aspect(self) -> float | None:
        if not self.aspect_locked.get(): return None
        try:
            parts = self.aspect_ratio.get().split(":")
            if len(parts) == 2: return float(parts[0]) / float(parts[1])
        except (ValueError, ZeroDivisionError): pass
        return 1.0

    def _on_press(self, event):
        self.drag_start = (event.x, event.y)
        if self.ghost_rect_id:
            self.canvas.delete(self.ghost_rect_id)
            self.ghost_rect_id = None

    def _on_drag(self, event):
        if self.drag_start is None: return
        sx, sy = self.drag_start
        ex, ey = event.x, event.y

        # Only clamp to CANVAS bounds, NOT image bounds
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        ex = max(0, min(ex, cw))
        ey = max(0, min(ey, ch))

        x1, y1 = sx, sy
        x2, y2 = ex, ey

        aspect = self._get_aspect()
        if aspect is not None:
            x1, y1, x2, y2 = self._constrain_aspect_canvas(x1, y1, x2, y2, aspect)

        if self.ghost_rect_id:
            self.canvas.delete(self.ghost_rect_id)
        self.ghost_rect_id = self.canvas.create_rectangle(
            x1, y1, x2, y2, outline="#00ff88", width=2, dash=(6, 3), tags="ghost"
        )

    def _on_release(self, event):
        if self.drag_start is None: return
        sx, sy = self.drag_start
        ex, ey = event.x, event.y
        self.drag_start = None

        if self.ghost_rect_id:
            self.canvas.delete(self.ghost_rect_id)
            self.ghost_rect_id = None

        # Clamp final release point to canvas bounds
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        ex = max(0, min(ex, cw))
        ey = max(0, min(ey, ch))
        sx = max(0, min(sx, cw))
        sy = max(0, min(sy, ch))

        x1, y1 = sx, sy
        x2, y2 = ex, ey

        if abs(x2 - x1) < 5 or abs(y2 - y1) < 5:
            if self.crop_rect_id:
                self.canvas.delete(self.crop_rect_id)
                self.crop_rect_id = None
            self.crop_box_display = None
            self.crop_box_orig = None
            self._update_info()
            return

        aspect = self._get_aspect()
        if aspect is not None:
            x1, y1, x2, y2 = self._constrain_aspect_canvas(x1, y1, x2, y2, aspect)

        # Normalize so x1<=x2, y1<=y2
        if x2 < x1: x1, x2 = x2, x1
        if y2 < y1: y1, y2 = y2, y1

        self.crop_box_display = [x1, y1, x2, y2]

        # Map to original image coordinates (CAN BE NEGATIVE or > image size)
        self.crop_box_orig = [
            int((x1 - self.offset_x) / self.scale_factor),
            int((y1 - self.offset_y) / self.scale_factor),
            int((x2 - self.offset_x) / self.scale_factor),
            int((y2 - self.offset_y) / self.scale_factor),
        ]

        self._draw_crop_rect()
        self._update_info()

    def _constrain_aspect_canvas(self, x1, y1, x2, y2, aspect):
        """Constrain rectangle to aspect ratio without clamping to image bounds."""
        w = x2 - x1
        h = y2 - y1
        if w == 0 and h == 0:
            return x1, y1, x2, y2

        if abs(w) / max(abs(h), 1) >= aspect:
            new_w = abs(h) * aspect
            new_w = math.copysign(new_w, w) if w != 0 else abs(h) * aspect
            x2 = x1 + new_w
        else:
            new_h = abs(w) / aspect
            new_h = math.copysign(new_h, h) if h != 0 else abs(w) / aspect
            y2 = y1 + new_h

        return x1, y1, x2, y2

    def _draw_crop_rect(self):
        if not self.crop_box_display: return
        x1, y1, x2, y2 = self.crop_box_display

        if self.crop_rect_id:
            self.canvas.delete(self.crop_rect_id)
        self.crop_rect_id = self.canvas.create_rectangle(
            x1, y1, x2, y2, outline="#00ff88", width=2, tags="crop"
        )
        
        if self.crop_box_orig:
            ox1, oy1, ox2, oy2 = self.crop_box_orig
            label = f"{ox2-ox1}×{oy2-oy1}"
            self.canvas.create_text(x2 + 2, y2 + 12, text=label,
                                    fill="#00ff88", anchor=tk.NW, font=("Consolas", 9), tags="crop")

    # =================================================================
    #  Crop & Save (Multi-threaded)
    # =================================================================
    def _crop_and_save(self):
        if self.original_image is None or not self.crop_box_orig:
            return

        out_dir = self.output_dir.get()
        if not out_dir:
            messagebox.showwarning("Warning", "Please select an output folder.")
            return
        os.makedirs(out_dir, exist_ok=True)

        x1, y1, x2, y2 = self.crop_box_orig
        
        # PIL's crop() automatically pads out-of-bounds areas with black for RGB images
        cropped_img = self.original_image.crop((x1, y1, x2, y2))

        src_path = self.image_paths[self.current_index]
        filename = os.path.basename(src_path)
        out_path = os.path.join(out_dir, filename)
        
        current_idx = self.current_index

        # Offload heavy disk I/O to Thread Pool
        self.executor.submit(self._background_save, cropped_img, out_path, current_idx)

        # Auto-advance immediately
        if self.current_index < len(self.image_paths) - 1:
            self._next_image()

    def _background_save(self, cropped_img, out_path, index):
        try:
            cropped_img.save(out_path, quality=95)
            self.root.after(0, self._on_save_complete, index)
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Save Error", f"Failed to save {out_path}:\n{e}"))

    def _on_save_complete(self, index):
        self.cropped_set.add(index)
        self._update_progress()
        self._update_info()

    def _reset_crop(self):
        if self.crop_rect_id:
            self.canvas.delete(self.crop_rect_id)
            self.crop_rect_id = None
        if self.ghost_rect_id:
            self.canvas.delete(self.ghost_rect_id)
            self.ghost_rect_id = None
        self.crop_box_display = None
        self.crop_box_orig = None
        self._update_info()

    # =================================================================
    #  Navigation & Info
    # =================================================================
    def _prev_image(self):
        if self.current_index > 0:
            self.current_index -= 1
            self._show_current_image()

    def _next_image(self):
        if self.current_index < len(self.image_paths) - 1:
            self.current_index += 1
            self._show_current_image()

    def _update_info(self):
        if not self.image_paths:
            self.info_var.set("Select an input folder to begin.")
            return
        path = self.image_paths[self.current_index]
        name = os.path.basename(path)
        iw, ih = self.original_image.size if self.original_image else (0, 0)
        done = f"  ✔ CROPPED" if self.current_index in self.cropped_set else ""
        crop_info = ""
        if self.crop_box_orig:
            cx1, cy1, cx2, cy2 = self.crop_box_orig
            crop_info = f"  |  Target Crop: {cx2-cx1}×{cy2-cy1}"

        self.info_var.set(
            f"[{self.current_index+1}/{len(self.image_paths)}]  {name}  ({iw}×{ih})"
            f"{crop_info}{done}"
        )

    def _update_progress(self):
        self.progress["value"] = len(self.cropped_set)


if __name__ == "__main__":
    root = tk.Tk()
    style = ttk.Style()
    available = style.theme_names()
    for theme in ("clam", "alt", "default"):
        if theme in available:
            style.theme_use(theme)
            break

    app = ImageCropperApp(root)
    root.mainloop()