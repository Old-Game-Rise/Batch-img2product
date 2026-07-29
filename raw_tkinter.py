import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import rawpy
import numpy as np
from PIL import Image, ImageTk
import os
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
from queue import Queue, Empty
import time
from scipy.ndimage import gaussian_filter
import gc  # Garbage collection for memory management
import psutil  # For memory monitoring
import json

# ----------------------------------------------------------------------
#  Memory-Safe RAW Processor for Large Batches
# ----------------------------------------------------------------------
class PhotoshopRAWProcessor:
    def __init__(self, root):
        self.root = root
        self.root.title("RAW Processor – Batch Safe")
        self.root.geometry("1300x850")

        # Memory management
        self.cpu_count = multiprocessing.cpu_count()
        # Limit workers based on available RAM (assume ~200MB per worker for safety)
        available_ram_gb = psutil.virtual_memory().available / (1024**3) if psutil else 8
        safe_workers = min(self.cpu_count, max(1, int(available_ram_gb / 0.5)))
        print(f"Using {safe_workers} workers (CPU cores: {self.cpu_count}, Available RAM: {available_ram_gb:.1f}GB)")
        self.thread_pool = ThreadPoolExecutor(max_workers=safe_workers)
        
        self.preview_queue = Queue(maxsize=2)
        self.last_update_time = 0
        self.pending_update = False

        # Processing state
        self.processing_cancelled = False
        self.batch_size = 10  # Process in batches to control memory
        
        # State
        self.input_dir = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.preview_imgtk = None
        self.current_index = 0
        self.image_files = []
        self.raw_version = tuple(map(int, rawpy.__version__.split('.')))

        # Basic adjustments
        self.exposure = tk.DoubleVar(value=0)
        self.contrast = tk.DoubleVar(value=0)
        self.highlights = tk.DoubleVar(value=0)
        self.shadows = tk.DoubleVar(value=0)
        self.whites = tk.DoubleVar(value=0)
        self.blacks = tk.DoubleVar(value=0)
        self.clarity = tk.DoubleVar(value=0)
        self.vibrance = tk.DoubleVar(value=0)
        self.saturation = tk.DoubleVar(value=0)

        # White balance
        self.temperature = tk.DoubleVar(value=0)
        self.tint = tk.DoubleVar(value=0)

        # Tone curve
        self.highlights_curve = tk.DoubleVar(value=0)
        self.lights_curve = tk.DoubleVar(value=0)
        self.darks_curve = tk.DoubleVar(value=0)
        self.shadows_curve = tk.DoubleVar(value=0)

        # HSL
        self.hsl = {
            'red':    {'hue': tk.DoubleVar(value=0), 'sat': tk.DoubleVar(value=0), 'lum': tk.DoubleVar(value=0)},
            'orange': {'hue': tk.DoubleVar(value=0), 'sat': tk.DoubleVar(value=0), 'lum': tk.DoubleVar(value=0)},
            'yellow': {'hue': tk.DoubleVar(value=0), 'sat': tk.DoubleVar(value=0), 'lum': tk.DoubleVar(value=0)},
            'green':  {'hue': tk.DoubleVar(value=0), 'sat': tk.DoubleVar(value=0), 'lum': tk.DoubleVar(value=0)},
            'aqua':   {'hue': tk.DoubleVar(value=0), 'sat': tk.DoubleVar(value=0), 'lum': tk.DoubleVar(value=0)},
            'blue':   {'hue': tk.DoubleVar(value=0), 'sat': tk.DoubleVar(value=0), 'lum': tk.DoubleVar(value=0)},
            'purple': {'hue': tk.DoubleVar(value=0), 'sat': tk.DoubleVar(value=0), 'lum': tk.DoubleVar(value=0)},
            'magenta':{'hue': tk.DoubleVar(value=0), 'sat': tk.DoubleVar(value=0), 'lum': tk.DoubleVar(value=0)},
        }

        # WB settings
        self.use_camera_wb = tk.BooleanVar(value=True)
        self.use_auto_wb = tk.BooleanVar(value=False)
        
        self.build_ui()
        self.start_preview_worker()

    def build_ui(self):
        main_pw = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pw.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        left_frame = ttk.Frame(main_pw, width=420)
        main_pw.add(left_frame)

        canvas = tk.Canvas(left_frame, highlightthickness=0, width=400)
        scrollbar = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        def on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", on_mousewheel)

        # File selection
        file_frame = ttk.LabelFrame(scrollable_frame, text="File Selection", padding=8)
        file_frame.pack(fill=tk.X, pady=4)
        ttk.Button(file_frame, text="Input Folder", command=self.choose_input).pack(fill=tk.X, pady=2)
        ttk.Label(file_frame, textvariable=self.input_dir, wraplength=380).pack(fill=tk.X)
        ttk.Button(file_frame, text="Output Folder", command=self.choose_output).pack(fill=tk.X, pady=2)
        ttk.Label(file_frame, textvariable=self.output_dir, wraplength=380).pack(fill=tk.X)

        # Navigation
        nav_frame = ttk.Frame(scrollable_frame)
        nav_frame.pack(fill=tk.X, pady=4)
        ttk.Button(nav_frame, text="◀", command=self.prev).pack(side=tk.LEFT)
        self.img_label = ttk.Label(nav_frame, text="0 / 0", font=('Arial', 10, 'bold'))
        self.img_label.pack(side=tk.LEFT, padx=15)
        ttk.Button(nav_frame, text="▶", command=self.next).pack(side=tk.LEFT)

        # White Balance
        wb_frame = ttk.LabelFrame(scrollable_frame, text="White Balance", padding=8)
        wb_frame.pack(fill=tk.X, pady=4)
        
        wb_mode_frame = ttk.Frame(wb_frame)
        wb_mode_frame.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(wb_mode_frame, text="As Shot", variable=self.use_camera_wb, 
                       value=True, command=self.schedule_preview).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(wb_mode_frame, text="Auto", variable=self.use_auto_wb, 
                       value=True, command=self.schedule_preview).pack(side=tk.LEFT, padx=5)
        
        self.add_slider(wb_frame, "Temperature", self.temperature, -2000, 2000, 50)
        self.add_slider(wb_frame, "Tint", self.tint, -100, 100, 1)

        # Basic adjustments
        basic_frame = ttk.LabelFrame(scrollable_frame, text="Basic", padding=8)
        basic_frame.pack(fill=tk.X, pady=4)
        self.add_slider(basic_frame, "Exposure", self.exposure, -5, 5, 0.1)
        self.add_slider(basic_frame, "Contrast", self.contrast, -100, 100, 1)
        self.add_slider(basic_frame, "Highlights", self.highlights, -100, 100, 1)
        self.add_slider(basic_frame, "Shadows", self.shadows, -100, 100, 1)
        self.add_slider(basic_frame, "Whites", self.whites, -100, 100, 1)
        self.add_slider(basic_frame, "Blacks", self.blacks, -100, 100, 1)
        
        # Presence
        presence_frame = ttk.LabelFrame(scrollable_frame, text="Presence", padding=8)
        presence_frame.pack(fill=tk.X, pady=4)
        self.add_slider(presence_frame, "Clarity", self.clarity, -100, 100, 1)
        self.add_slider(presence_frame, "Vibrance", self.vibrance, -100, 100, 1)
        self.add_slider(presence_frame, "Saturation", self.saturation, -100, 100, 1)

        # Tone Curve
        curve_frame = ttk.LabelFrame(scrollable_frame, text="Tone Curve", padding=8)
        curve_frame.pack(fill=tk.X, pady=4)
        self.add_slider(curve_frame, "Highlights", self.highlights_curve, -100, 100, 1)
        self.add_slider(curve_frame, "Lights", self.lights_curve, -100, 100, 1)
        self.add_slider(curve_frame, "Darks", self.darks_curve, -100, 100, 1)
        self.add_slider(curve_frame, "Shadows", self.shadows_curve, -100, 100, 1)

        # HSL
        self.hsl_frame = ttk.LabelFrame(scrollable_frame, text="HSL / Color Mixer", padding=8)
        self.hsl_frame.pack(fill=tk.X, pady=4)
        self.hsl_visible = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.hsl_frame, text="Show HSL Controls", variable=self.hsl_visible,
                        command=self.toggle_hsl).pack(anchor=tk.W, pady=2)
        self.hsl_content = ttk.Frame(self.hsl_frame)

        for color in self.hsl:
            color_frame = ttk.LabelFrame(self.hsl_content, text=color.capitalize(), padding=4)
            color_frame.pack(fill=tk.X, pady=2)
            sliders_frame = ttk.Frame(color_frame)
            sliders_frame.pack(fill=tk.X)
            self.add_slider(sliders_frame, "Hue", self.hsl[color]['hue'], -100, 100, 1)
            self.add_slider(sliders_frame, "Sat", self.hsl[color]['sat'], -100, 100, 1)
            self.add_slider(sliders_frame, "Lum", self.hsl[color]['lum'], -100, 100, 1)

        # Batch processing settings
        batch_frame = ttk.LabelFrame(scrollable_frame, text="Batch Processing", padding=8)
        batch_frame.pack(fill=tk.X, pady=4)
        
        ttk.Label(batch_frame, text="Images per batch:").pack(side=tk.LEFT, padx=5)
        self.batch_size_var = tk.IntVar(value=10)
        ttk.Spinbox(batch_frame, from_=1, to=50, textvariable=self.batch_size_var, 
                   width=5).pack(side=tk.LEFT, padx=5)
        ttk.Label(batch_frame, text="(Lower = safer, Higher = faster)").pack(side=tk.LEFT, padx=5)

        # Buttons
        btn_frame = ttk.Frame(scrollable_frame)
        btn_frame.pack(fill=tk.X, pady=10)
        ttk.Button(btn_frame, text="Reset All", command=self.reset).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="Process Current", command=self.process_current).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="Process All", command=self.process_all).pack(side=tk.LEFT, padx=4)
        self.cancel_btn = ttk.Button(btn_frame, text="Cancel", command=self.cancel_processing, state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.LEFT, padx=4)

        # Preview
        right_frame = ttk.Frame(main_pw)
        main_pw.add(right_frame)

        preview_frame = ttk.LabelFrame(right_frame, text="Preview", padding=8)
        preview_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(preview_frame, bg='gray15')
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Progress section
        progress_frame = ttk.Frame(preview_frame)
        progress_frame.pack(fill=tk.X, pady=4)
        
        self.progress = ttk.Progressbar(progress_frame, mode='determinate')
        self.progress.pack(fill=tk.X, pady=2)
        
        self.progress_label = ttk.Label(progress_frame, text="", font=('Arial', 9))
        self.progress_label.pack(fill=tk.X)
        
        self.memory_label = ttk.Label(progress_frame, text="", font=('Arial', 8))
        self.memory_label.pack(fill=tk.X)

        self.status = tk.StringVar(value="Ready - Select input folder to begin")
        ttk.Label(self.root, textvariable=self.status, relief=tk.SUNKEN, anchor=tk.W).pack(
            side=tk.BOTTOM, fill=tk.X)

        # Start memory monitor
        self.monitor_memory()

    def monitor_memory(self):
        """Periodically update memory usage display."""
        try:
            process = psutil.Process()
            mem_info = process.memory_info()
            mem_mb = mem_info.rss / (1024 * 1024)
            total_ram = psutil.virtual_memory().total / (1024**3)
            available_ram = psutil.virtual_memory().available / (1024**3)
            self.memory_label.config(
                text=f"RAM: {mem_mb:.0f}MB used | System: {available_ram:.1f}GB free of {total_ram:.1f}GB"
            )
        except:
            pass
        self.root.after(2000, self.monitor_memory)

    def toggle_hsl(self):
        if self.hsl_visible.get():
            self.hsl_content.pack(fill=tk.X, pady=4)
        else:
            self.hsl_content.pack_forget()

    def add_slider(self, parent, label, variable, from_, to, step=1):
        f = ttk.Frame(parent)
        f.pack(fill=tk.X, pady=1)
        ttk.Label(f, text=label, width=12, font=('Arial', 9)).pack(side=tk.LEFT)
        scale = ttk.Scale(f, from_=from_, to=to, variable=variable,
                          command=lambda v: self.slider_changed())
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        val_lbl = ttk.Label(f, width=7, font=('Arial', 9))
        val_lbl.pack(side=tk.RIGHT)
        variable.trace('w', lambda *a, lbl=val_lbl, var=variable: 
                      lbl.configure(text=f"{var.get():.1f}"))
        val_lbl.configure(text=f"{variable.get():.1f}")

    def choose_input(self):
        folder = filedialog.askdirectory()
        if folder:
            self.input_dir.set(folder)
            threading.Thread(target=self.load_images, args=(folder,), daemon=True).start()

    def load_images(self, folder):
        self.status.set("Scanning for RAW images...")
        exts = ['.cr2','.cr3','.nef','.arw','.dng','.orf','.rw2','.pef','.raf',
                '.3fr','.ari','.srf','.sr2','.bay','.crw','.dcr','.kdc','.erf',
                '.mef','.mrw','.nrw','.ptx','.r3d','.raw','.rwl','.srw','.x3f']
        self.image_files = []
        for ext in exts:
            self.image_files.extend(Path(folder).glob(f'*{ext}'))
            self.image_files.extend(Path(folder).glob(f'*{ext.upper()}'))
        self.root.after(0, self._on_images_loaded)

    def _on_images_loaded(self):
        if self.image_files:
            self.current_index = 0
            self.status.set(f"Loaded {len(self.image_files)} RAW images")
            self.schedule_preview()
        else:
            self.status.set("No RAW images found")
            messagebox.showwarning("No images", "No RAW files found in the selected folder.")

    def choose_output(self):
        folder = filedialog.askdirectory()
        if folder:
            self.output_dir.set(folder)
            self.status.set(f"Output folder set: {folder}")

    def prev(self):
        if self.image_files and self.current_index > 0:
            self.current_index -= 1
            self.schedule_preview()
    
    def next(self):
        if self.image_files and self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.schedule_preview()

    def start_preview_worker(self):
        def worker():
            while True:
                try:
                    path, params = self.preview_queue.get(timeout=1)
                    if path is None:
                        break
                    img = self.render_preview(path, params)
                    if img is not None:
                        self.root.after(0, lambda i=img: self.show_preview(i))
                except Empty:
                    continue
                except Exception as e:
                    print(f"Preview worker error: {e}")
        threading.Thread(target=worker, daemon=True).start()

    def slider_changed(self):
        now = time.time()
        if now - self.last_update_time > 0.05:
            self.last_update_time = now
            self.schedule_preview()
        else:
            if not self.pending_update:
                self.pending_update = True
                self.root.after(60, self._debounced_update)

    def _debounced_update(self):
        self.pending_update = False
        self.last_update_time = time.time()
        self.schedule_preview()

    def schedule_preview(self):
        if not self.image_files:
            return
        while not self.preview_queue.empty():
            try:
                self.preview_queue.get_nowait()
            except Empty:
                break
        params = self.collect_parameters()
        self.preview_queue.put((self.image_files[self.current_index], params))

    def collect_parameters(self):
        return {
            'exposure': self.exposure.get(),
            'contrast': self.contrast.get(),
            'highlights': self.highlights.get(),
            'shadows': self.shadows.get(),
            'whites': self.whites.get(),
            'blacks': self.blacks.get(),
            'clarity': self.clarity.get(),
            'vibrance': self.vibrance.get(),
            'saturation': self.saturation.get(),
            'temperature': self.temperature.get(),
            'tint': self.tint.get(),
            'highlights_curve': self.highlights_curve.get(),
            'lights_curve': self.lights_curve.get(),
            'darks_curve': self.darks_curve.get(),
            'shadows_curve': self.shadows_curve.get(),
            'hsl': {color: {k: v.get() for k, v in d.items()} for color, d in self.hsl.items()},
            'use_camera_wb': self.use_camera_wb.get(),
            'use_auto_wb': self.use_auto_wb.get()
        }

    # ------------------------------------------------------------------
    #  IMPROVED RENDERING - Same as before (abbreviated for space)
    # ------------------------------------------------------------------
    def render_preview(self, raw_path, params):
        """Render preview with proper color handling."""
        try:
            with rawpy.imread(str(raw_path)) as raw:
                if params['use_auto_wb'] or params['use_camera_wb']:
                    wb = raw.camera_whitebalance
                else:
                    wb = [2.0, 1.0, 1.0, 2.0]
                
                wb = self._adjust_white_balance(wb, params['temperature'], params['tint'])
                
                rgb = raw.postprocess(
                    use_camera_wb=False,
                    user_wb=wb,
                    half_size=True,
                    no_auto_bright=True,
                    output_color=rawpy.ColorSpace.sRGB,
                    bright=1.0,
                    exp_shift=0,
                    highlight_mode=0
                )
                
                img = rgb.astype(np.float32)
                img_max = np.percentile(img, 99.9)
                if img_max > 0:
                    img = img / img_max
                
                if params['exposure'] != 0:
                    img = img * (2.0 ** params['exposure'])
                
                img = self._soft_clip(img)
                img = self.apply_adjustments(img, params)
                img = self._apply_gamma(img)
                
                return (np.clip(img, 0, 1) * 255).astype(np.uint8)
                
        except Exception as e:
            print(f"Preview error: {e}")
            return None

    def _soft_clip(self, img):
        high_mask = img > 1.0
        if np.any(high_mask):
            excess = img[high_mask] - 1.0
            img[high_mask] = 1.0 + excess * np.exp(-excess)
        low_mask = img < 0.0
        if np.any(low_mask):
            img[low_mask] = 0.0
        return img

    def _apply_gamma(self, img):
        linear_mask = img <= 0.0031308
        img[linear_mask] = img[linear_mask] * 12.92
        img[~linear_mask] = 1.055 * np.power(img[~linear_mask], 1.0/2.4) - 0.055
        return img

    def _adjust_white_balance(self, cam_wb, temp, tint):
        wb = list(cam_wb)
        while len(wb) < 3:
            wb.append(1.0)
        
        temp_factor = temp / 5500.0
        wb[0] *= (1.0 + temp_factor * 0.5)
        if len(wb) > 3:
            wb[2] *= (1.0 - temp_factor * 0.3)
        else:
            wb[2] *= (1.0 - temp_factor * 0.3)
        
        tint_factor = tint / 100.0
        if len(wb) > 3:
            wb[1] *= (1.0 + tint_factor * 0.3)
            wb[3] *= (1.0 + tint_factor * 0.3)
        else:
            wb[1] *= (1.0 + tint_factor * 0.3)
        
        green_val = wb[1] if len(wb) > 1 else 1.0
        if green_val > 0:
            wb = [w / green_val for w in wb]
        
        wb = [max(0.001, w) for w in wb]
        return wb

    def apply_adjustments(self, img, p):
        img = np.clip(img, 0.0001, 100.0)
        img = self._apply_basic_tone(img, p)
        img = self._apply_contrast(img, p['contrast'])
        img = self._apply_clarity(img, p['clarity'])
        img = self._apply_vibrance_saturation(img, p['vibrance'], p['saturation'])
        img = self._apply_tone_curve(img, p)
        img = self._apply_hsl(img, p['hsl'])
        return np.clip(img, 0.0, 1.0)

    def _apply_basic_tone(self, img, p):
        highlights = p['highlights'] / 100.0
        shadows = p['shadows'] / 100.0
        whites = p['whites'] / 100.0
        blacks = p['blacks'] / 100.0
        
        result = np.zeros_like(img)
        for c in range(3):
            channel = img[:,:,c].copy()
            
            if highlights != 0:
                weight = np.clip((channel - 0.5) / 0.5, 0, 1) ** 2
                channel = channel - highlights * 0.5 * weight * channel
            
            if shadows != 0:
                weight = np.clip((0.5 - channel) / 0.5, 0, 1) ** 2
                channel = channel + shadows * 0.5 * weight * (1.0 - channel)
            
            if whites != 0:
                weight = np.clip((channel - 0.7) / 0.3, 0, 1) ** 1.5
                channel = channel + whites * 0.15 * weight
            
            if blacks != 0:
                weight = np.clip((0.3 - channel) / 0.3, 0, 1) ** 1.5
                channel = channel - blacks * 0.15 * weight
            
            result[:,:,c] = np.clip(channel, 0, 1)
        return result

    def _apply_contrast(self, img, contrast):
        if contrast == 0:
            return img
        contrast = contrast / 100.0
        lum = 0.2126 * img[:,:,0] + 0.7152 * img[:,:,1] + 0.0722 * img[:,:,2]
        if contrast > 0:
            lum_processed = np.where(lum <= 0.5, 0.5 * (2.0 * lum) ** (1.0 + contrast),
                                    1.0 - 0.5 * (2.0 * (1.0 - lum)) ** (1.0 + contrast))
        else:
            contrast = abs(contrast)
            lum_processed = np.where(lum <= 0.5, 0.5 * (2.0 * lum) ** (1.0 / (1.0 + contrast)),
                                    1.0 - 0.5 * (2.0 * (1.0 - lum)) ** (1.0 / (1.0 + contrast)))
        ratio = np.divide(lum_processed, lum, out=np.ones_like(lum), where=lum>0.001)
        ratio = np.clip(ratio, 0.01, 100.0)
        return np.clip(img * ratio[:,:,np.newaxis], 0, 1)

    def _apply_clarity(self, img, clarity):
        if clarity == 0:
            return img
        clarity = clarity / 100.0
        lum = 0.2126 * img[:,:,0] + 0.7152 * img[:,:,1] + 0.0722 * img[:,:,2]
        blurred = gaussian_filter(lum, sigma=2.0)
        detail = lum - blurred
        midtone_weight = 1.0 - np.abs(lum - 0.5) * 2.0
        enhancement = clarity * 0.3 * detail * midtone_weight
        return np.clip(img + enhancement[:,:,np.newaxis], 0, 1)

    def _apply_vibrance_saturation(self, img, vibrance, saturation):
        if vibrance == 0 and saturation == 0:
            return img
        vibrance = vibrance / 100.0
        saturation = saturation / 100.0
        hsl = self._rgb_to_hsl(img)
        sat_adjustment = saturation
        if vibrance != 0:
            current_sat = hsl[:,:,1]
            hue = hsl[:,:,0]
            skin_tone_mask = np.exp(-((hue - 0.08) / 0.05) ** 2)
            vib_mask = (1.0 - current_sat) * (1.0 - 0.5 * skin_tone_mask)
            sat_adjustment += vibrance * vib_mask
        hsl[:,:,1] = np.clip(hsl[:,:,1] * (1.0 + sat_adjustment), 0, 1)
        return self._hsl_to_rgb(hsl)

    def _apply_tone_curve(self, img, p):
        hc = p['highlights_curve'] / 100.0
        lc = p['lights_curve'] / 100.0
        dc = p['darks_curve'] / 100.0
        sc = p['shadows_curve'] / 100.0
        if hc == 0 and lc == 0 and dc == 0 and sc == 0:
            return img
        lum = 0.2126 * img[:,:,0] + 0.7152 * img[:,:,1] + 0.0722 * img[:,:,2]
        lum_processed = lum.copy()
        for region, amount in [(slice(0.75, 1.0), hc), (slice(0.5, 0.75), lc),
                                (slice(0.25, 0.5), dc), (slice(0.0, 0.25), sc)]:
            if amount == 0:
                continue
            if region.start == 0.0:
                mask = lum < 0.25
                weight = (0.25 - lum[mask]) / 0.25
                lum_processed[mask] -= amount * 0.2 * weight * (1.0 - lum[mask])
            elif region.start == 0.25:
                mask = (lum >= 0.25) & (lum < 0.5)
                weight = 1.0 - np.abs(lum[mask] - 0.375) / 0.125
                lum_processed[mask] -= amount * 0.2 * weight * (1.0 - lum[mask])
            elif region.start == 0.5:
                mask = (lum >= 0.5) & (lum < 0.75)
                weight = 1.0 - np.abs(lum[mask] - 0.625) / 0.125
                lum_processed[mask] += amount * 0.2 * weight * lum[mask]
            else:
                mask = lum >= 0.75
                weight = (lum[mask] - 0.75) / 0.25
                lum_processed[mask] += amount * 0.2 * weight * lum[mask]
        ratio = np.divide(lum_processed, lum, out=np.ones_like(lum), where=lum>0.001)
        ratio = np.clip(ratio, 0.01, 100.0)
        return np.clip(img * ratio[:,:,np.newaxis], 0, 1)

    def _apply_hsl(self, img, hsl_params):
        any_adjustment = False
        for color, adj in hsl_params.items():
            if adj['hue'] != 0 or adj['sat'] != 0 or adj['lum'] != 0:
                any_adjustment = True
                break
        if not any_adjustment:
            return img
        hsl = self._rgb_to_hsl(img)
        hue_ranges = {
            'red': [(0.95, 1.0), (0.0, 0.05)], 'orange': [(0.05, 0.12)],
            'yellow': [(0.12, 0.22)], 'green': [(0.22, 0.45)],
            'aqua': [(0.45, 0.58)], 'blue': [(0.58, 0.68)],
            'purple': [(0.68, 0.82)], 'magenta': [(0.82, 0.95)]
        }
        for color, ranges in hue_ranges.items():
            adj = hsl_params[color]
            if adj['hue'] == 0 and adj['sat'] == 0 and adj['lum'] == 0:
                continue
            mask = self._create_hsl_mask(hsl[:,:,0], ranges)
            if not np.any(mask > 0.01):
                continue
            h_shift = adj['hue'] / 100.0 * 0.3
            s_shift = adj['sat'] / 100.0
            l_shift = adj['lum'] / 100.0
            if h_shift != 0:
                hsl[:,:,0] = (hsl[:,:,0] + h_shift * mask) % 1.0
            if s_shift != 0:
                hsl[:,:,1] = np.clip(hsl[:,:,1] + s_shift * 0.3 * mask, 0, 1)
            if l_shift != 0:
                hsl[:,:,2] = np.clip(hsl[:,:,2] + l_shift * 0.3 * mask, 0, 1)
        return self._hsl_to_rgb(hsl)

    def _create_hsl_mask(self, hue_channel, ranges):
        mask = np.zeros_like(hue_channel, dtype=np.float32)
        for h_min, h_max in ranges:
            range_width = h_max - h_min
            if range_width == 0:
                continue
            center = (h_min + h_max) / 2
            if h_min > h_max:
                dist = np.minimum(np.abs(hue_channel - center), 1.0 - np.abs(hue_channel - center))
            else:
                dist = np.abs(hue_channel - center)
            feather = np.exp(-(dist / (range_width * 0.3)) ** 2)
            mask = np.maximum(mask, feather)
        return np.clip(mask, 0, 1)

    def _rgb_to_hsl(self, rgb):
        r, g, b = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]
        max_val = np.max(rgb, axis=-1)
        min_val = np.min(rgb, axis=-1)
        l = (max_val + min_val) / 2.0
        s = np.zeros_like(l)
        delta = max_val - min_val
        non_zero = delta > 1e-10
        s[non_zero] = np.where(l[non_zero] < 0.5, delta[non_zero] / (max_val[non_zero] + min_val[non_zero]),
                              delta[non_zero] / (2.0 - max_val[non_zero] - min_val[non_zero]))
        h = np.zeros_like(l)
        mask = delta > 1e-10
        red_mask = mask & (max_val == r)
        h[red_mask] = ((g[red_mask] - b[red_mask]) / delta[red_mask]) % 6
        green_mask = mask & (max_val == g) & ~red_mask
        h[green_mask] = ((b[green_mask] - r[green_mask]) / delta[green_mask]) + 2
        blue_mask = mask & (max_val == b) & ~red_mask & ~green_mask
        h[blue_mask] = ((r[blue_mask] - g[blue_mask]) / delta[blue_mask]) + 4
        h = (h / 6.0) % 1.0
        return np.stack([h, s, l], axis=-1)

    def _hsl_to_rgb(self, hsl):
        h, s, l = hsl[:,:,0], hsl[:,:,1], hsl[:,:,2]
        def hue_to_rgb(p, q, t):
            t = np.mod(t, 1.0)
            result = np.zeros_like(t)
            mask = t < 1/6
            result[mask] = p[mask] + (q[mask] - p[mask]) * 6.0 * t[mask]
            mask = (t >= 1/6) & (t < 1/2)
            result[mask] = q[mask]
            mask = (t >= 1/2) & (t < 2/3)
            result[mask] = p[mask] + (q[mask] - p[mask]) * (2/3 - t[mask]) * 6.0
            mask = t >= 2/3
            result[mask] = p[mask]
            return result
        q = np.where(l < 0.5, l * (1.0 + s), l + s - l * s)
        p = 2.0 * l - q
        r = hue_to_rgb(p, q, h + 1/3)
        g = hue_to_rgb(p, q, h)
        b = hue_to_rgb(p, q, h - 1/3)
        return np.stack([r, g, b], axis=-1)

    # ------------------------------------------------------------------
    #  Display preview
    # ------------------------------------------------------------------
    def show_preview(self, img_array):
        try:
            pil = Image.fromarray(img_array)
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw > 1 and ch > 1:
                pil.thumbnail((cw-20, ch-20), Image.Resampling.LANCZOS)
            self.preview_imgtk = ImageTk.PhotoImage(pil)
            self.canvas.delete("all")
            self.canvas.create_image(cw//2 if cw>1 else 300,
                                     ch//2 if ch>1 else 300,
                                     image=self.preview_imgtk, anchor=tk.CENTER)
            if self.image_files:
                self.img_label.config(text=f"{self.current_index+1} / {len(self.image_files)}")
        except Exception as e:
            print(f"Display error: {e}")

    # ==================================================================
    #  MEMORY-SAFE BATCH PROCESSING
    # ==================================================================
    def cancel_processing(self):
        """Cancel ongoing batch processing."""
        self.processing_cancelled = True
        self.status.set("Cancelling... (finishing current batch)")
        self.cancel_btn.config(state=tk.DISABLED)

    def process_current(self):
        if not self.image_files or not self.output_dir.get():
            messagebox.showwarning("Missing", "Please select input and output folders first.")
            return
        self.progress.start()
        threading.Thread(target=self._proc_current_thread, daemon=True).start()

    def _proc_current_thread(self):
        try:
            p = self.image_files[self.current_index]
            out = Path(self.output_dir.get()) / (p.stem + ".jpg")
            params = self.collect_parameters()
            self.status.set(f"Processing {p.name}...")
            ok = self._process_single_image(p, out, params)
            self.root.after(0, self.progress.stop)
            if ok:
                self.status.set(f"Saved: {out.name}")
                messagebox.showinfo("Done", f"Image saved as:\n{out}")
            else:
                self.status.set("Error processing image")
                messagebox.showerror("Error", "Failed to process the image.")
        except Exception as e:
            self.root.after(0, self.progress.stop)
            self.status.set(str(e))

    def _process_single_image(self, raw_path, out_path, params):
        """Process a single image with proper cleanup."""
        try:
            with rawpy.imread(str(raw_path)) as raw:
                if params['use_auto_wb'] or params['use_camera_wb']:
                    wb = raw.camera_whitebalance
                else:
                    wb = [2.0, 1.0, 1.0, 2.0]
                
                wb = self._adjust_white_balance(wb, params['temperature'], params['tint'])
                
                rgb = raw.postprocess(
                    use_camera_wb=False,
                    user_wb=wb,
                    half_size=False,
                    no_auto_bright=True,
                    output_color=rawpy.ColorSpace.sRGB,
                    bright=1.0,
                    exp_shift=0,
                    highlight_mode=0
                )
                
                img = rgb.astype(np.float32)
                del rgb  # Free memory
                gc.collect()
                
                img_max = np.percentile(img, 99.9)
                if img_max > 0:
                    img = img / img_max
                
                if params['exposure'] != 0:
                    img = img * (2.0 ** params['exposure'])
                
                img = self._soft_clip(img)
                img = self.apply_adjustments(img, params)
                img = self._apply_gamma(img)
                
                # Convert to 8-bit and save
                img_8bit = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                del img  # Free float array
                
                final = Image.fromarray(img_8bit)
                final.save(out_path, 'JPEG', quality=95, optimize=True)
                
                del final, img_8bit
                gc.collect()
                
                return True
                
        except Exception as e:
            print(f"Error processing {raw_path}: {e}")
            import traceback
            traceback.print_exc()
            return False

    def process_all(self):
        """Start batch processing with memory safety."""
        if not self.image_files or not self.output_dir.get():
            messagebox.showwarning("Missing", "Please select input and output folders first.")
            return
        
        # Confirm before processing large batches
        count = len(self.image_files)
        if count > 100:
            response = messagebox.askyesno(
                "Large Batch Confirmation",
                f"You're about to process {count} images.\n\n"
                f"Estimated time: {count * 2 // 60} minutes\n"
                f"Output: {self.output_dir.get()}\n\n"
                "Make sure you have enough disk space.\n"
                "You can cancel during processing.\n\n"
                "Continue?"
            )
            if not response:
                return
        
        self.processing_cancelled = False
        self.cancel_btn.config(state=tk.NORMAL)
        self.progress.config(mode='determinate', maximum=count, value=0)
        self.progress_label.config(text=f"0 / {count} processed")
        
        threading.Thread(target=self._batch_process_safe, daemon=True).start()

    def _batch_process_safe(self):
        """Process images in controlled batches to manage memory."""
        params = self.collect_parameters()
        total = len(self.image_files)
        processed = 0
        failed = 0
        skipped = 0
        batch_size = self.batch_size_var.get()
        
        # Create resume file for crash recovery
        resume_file = Path(self.output_dir.get()) / ".batch_progress.json"
        
        # Load previous progress if exists
        if resume_file.exists():
            try:
                with open(resume_file, 'r') as f:
                    progress_data = json.load(f)
                response = messagebox.askyesno(
                    "Resume Previous Batch?",
                    f"Found previous batch progress:\n"
                    f"Processed: {progress_data['processed']}/{progress_data['total']}\n"
                    f"Failed: {progress_data['failed']}\n\n"
                    "Resume from where it left off?"
                )
                if response:
                    processed = progress_data['processed']
                    failed = progress_data['failed']
                    skipped = progress_data['skipped']
                    self.progress['value'] = processed + failed + skipped
            except:
                pass
        
        self.status.set(f"Starting batch processing: {total} images in batches of {batch_size}")
        
        start_time = time.time()
        
        # Process in batches
        for batch_start in range(processed + failed + skipped, total, batch_size):
            if self.processing_cancelled:
                self.status.set(f"Cancelled after {processed + failed + skipped}/{total} images")
                # Save progress
                self._save_progress(resume_file, processed, failed, skipped, total)
                break
            
            batch_end = min(batch_start + batch_size, total)
            batch = self.image_files[batch_start:batch_end]
            
            self.status.set(f"Batch {batch_start//batch_size + 1}: Processing images {batch_start+1}-{batch_end} of {total}")
            
            # Process batch with limited parallelism
            futures = []
            for i, img_path in enumerate(batch):
                if self.processing_cancelled:
                    break
                
                out_path = Path(self.output_dir.get()) / (img_path.stem + ".jpg")
                
                # Skip if already exists (optional - can remove if you want overwrite)
                if out_path.exists():
                    skipped += 1
                    continue
                
                # Submit with limited workers
                future = self.thread_pool.submit(self._process_single_image, img_path, out_path, params)
                futures.append((future, img_path.name, batch_start + i))
            
            # Wait for batch to complete
            for future, name, idx in futures:
                if self.processing_cancelled:
                    future.cancel()
                    continue
                
                try:
                    success = future.result(timeout=300)  # 5 minute timeout per image
                    if success:
                        processed += 1
                    else:
                        failed += 1
                except Exception as e:
                    failed += 1
                    print(f"Error processing {name}: {e}")
                
                # Update progress
                progress = processed + failed + skipped
                self.root.after(0, lambda p=progress, t=total: self._update_progress(p, t))
                
                # Calculate ETA
                if progress > 0:
                    elapsed = time.time() - start_time
                    eta = (elapsed / progress) * (total - progress)
                    self.root.after(0, lambda e=eta: self.status.set(
                        f"Progress: {progress}/{total} | ETA: {e/60:.1f} min"
                    ))
            
            # Force garbage collection after each batch
            gc.collect()
            
            # Save progress after each batch
            self._save_progress(resume_file, processed, failed, skipped, total)
            
            # Check memory and adjust batch size if needed
            try:
                available_ram = psutil.virtual_memory().available / (1024**3)
                if available_ram < 1.0:  # Less than 1GB free
                    self.batch_size_var.set(max(1, batch_size // 2))
                    self.root.after(0, lambda: messagebox.showwarning(
                        "Low Memory",
                        f"System running low on memory ({available_ram:.1f}GB free).\n"
                        f"Reducing batch size to {self.batch_size_var.get()}."
                    ))
            except:
                pass
        
        # Cleanup
        self.root.after(0, self.progress.stop)
        
        # Final status
        elapsed = time.time() - start_time
        final_msg = (
            f"Batch processing complete!\n\n"
            f"Total: {total} images\n"
            f"Processed: {processed}\n"
            f"Failed: {failed}\n"
            f"Skipped (existing): {skipped}\n"
            f"Time: {elapsed/60:.1f} minutes\n"
            f"Output: {self.output_dir.get()}"
        )
        
        self.root.after(0, lambda: self.status.set(f"Complete: {processed}/{total} in {elapsed/60:.1f} min"))
        self.root.after(0, lambda: messagebox.showinfo("Batch Complete", final_msg))
        self.root.after(0, lambda: self.cancel_btn.config(state=tk.DISABLED))
        
        # Remove resume file on success
        if resume_file.exists() and not self.processing_cancelled:
            resume_file.unlink()

    def _save_progress(self, resume_file, processed, failed, skipped, total):
        """Save batch progress for crash recovery."""
        try:
            progress_data = {
                'processed': processed,
                'failed': failed,
                'skipped': skipped,
                'total': total,
                'timestamp': time.time()
            }
            with open(resume_file, 'w') as f:
                json.dump(progress_data, f)
        except:
            pass

    def _update_progress(self, current, total):
        """Update progress bar and label."""
        self.progress['value'] = current
        self.progress_label.config(text=f"{current} / {total} processed")

    def reset(self):
        self.exposure.set(0)
        self.contrast.set(0)
        self.highlights.set(0)
        self.shadows.set(0)
        self.whites.set(0)
        self.blacks.set(0)
        self.clarity.set(0)
        self.vibrance.set(0)
        self.saturation.set(0)
        self.temperature.set(0)
        self.tint.set(0)
        self.highlights_curve.set(0)
        self.lights_curve.set(0)
        self.darks_curve.set(0)
        self.shadows_curve.set(0)
        self.use_camera_wb.set(True)
        self.use_auto_wb.set(False)
        
        for color in self.hsl.values():
            color['hue'].set(0)
            color['sat'].set(0)
            color['lum'].set(0)
        
        self.schedule_preview()
        self.status.set("All settings reset to default")

    def __del__(self):
        try:
            self.thread_pool.shutdown(wait=False)
        except:
            pass


if __name__ == "__main__":
    required = {'rawpy': 'rawpy', 'numpy': 'numpy', 'PIL': 'Pillow', 
                'scipy.ndimage': 'scipy', 'psutil': 'psutil'}
    missing = []
    
    for module, package in required.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"Installing missing packages: {missing}")
        import subprocess
        subprocess.check_call(['pip', 'install'] + missing)
        print("Please restart the application.")
        exit()
    
    root = tk.Tk()
    app = PhotoshopRAWProcessor(root)
    root.mainloop()