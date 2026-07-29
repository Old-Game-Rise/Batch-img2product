import os
from PIL import Image
import glob

def resize_and_save_jpg(input_path, output_dir=None, target_size=(2048, 2048), quality=60):
    """
    Resize a JPG image to target size and save with GA prefix
    
    Args:
        input_path: Path to the input JPG file
        output_dir: Directory to save output files (if None, same as input)
        target_size: Tuple of (width, height) for resizing
        quality: JPEG quality percentage (1-100)
    """
    try:
        # Open the image
        with Image.open(input_path) as img:
            # Convert to RGB if necessary (e.g., for PNG with transparency)
            if img.mode not in ('RGB', 'L'):
                img = img.convert('RGB')
            
            # Resize the image while maintaining aspect ratio
            img.thumbnail(target_size, Image.Resampling.LANCZOS)
            
            # Create output filename with GA prefix
            filename = os.path.basename(input_path)
            name, ext = os.path.splitext(filename)
            output_filename = f"GA{name}.jpg"
            
            # Determine output directory
            if output_dir is None:
                output_dir = os.path.dirname(input_path)
            
            # Create output directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)
            
            output_path = os.path.join(output_dir, output_filename)
            
            # Save the image with specified quality
            img.save(output_path, 'JPEG', quality=quality, optimize=True)
            
            print(f"✓ Processed: {filename} -> {output_filename}")
            return True
            
    except Exception as e:
        print(f"✗ Error processing {input_path}: {str(e)}")
        return False

def batch_resize_jpg(input_pattern="*.jpg", output_dir=None, target_size=(2048, 2048), quality=60):
    """
    Batch resize multiple JPG files
    
    Args:
        input_pattern: Pattern to match input files (e.g., "*.jpg", "*.jpeg")
        output_dir: Directory to save output files
        target_size: Tuple of (width, height) for resizing
        quality: JPEG quality percentage
    """
    # Find all matching files
    files = glob.glob(input_pattern, recursive=True)
    
    # Also include .jpeg files
    files.extend(glob.glob(input_pattern.replace('.jpg', '.jpeg'), recursive=True))
    files = list(set(files))  # Remove duplicates
    
    if not files:
        print(f"No files found matching pattern: {input_pattern}")
        return
    
    print(f"Found {len(files)} file(s) to process")
    print("-" * 50)
    
    successful = 0
    for file_path in files:
        if resize_and_save_jpg(file_path, output_dir, target_size, quality):
            successful += 1
    
    print("-" * 50)
    print(f"Complete! Successfully processed {successful} out of {len(files)} files")

# Example usage
if __name__ == "__main__":
    # Process all JPG files in current directory
    #batch_resize_jpg("*.jpg", output_dir="resized_images", target_size=(2048, 2048), quality=60)
    
    # You can also process a specific folder:
    batch_resize_jpg("Final imagery/*.jpg", output_dir="Use Images")
    
    # Or process a single file:
    # resize_and_save_jpg("example.jpg", output_dir="output", target_size=(2048, 2048), quality=60)