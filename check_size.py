import os
from PIL import Image

folder_path = r"C:\Users\HP\OneDrive\Documents\sih2025\RAUNE-Net\results_ugan_uieb100\UIEB100\single\predicted"

# accepted image formats
valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif"}

for filename in os.listdir(folder_path):
    file_path = os.path.join(folder_path, filename)
    
    # skip if not a file
    if not os.path.isfile(file_path):
        continue
    
    # skip non-image files
    ext = os.path.splitext(filename)[1].lower()
    if ext not in valid_ext:
        continue

    # open image
    img = Image.open(file_path)
    width, height = img.size

    # file size in KB
    file_size_kb = os.path.getsize(file_path) / 1024

    print(f"Image: {filename}")
    print(f" - Dimensions: {width} x {height}")
    print(f" - File Size: {file_size_kb:.2f} KB\n")
