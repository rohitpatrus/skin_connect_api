import os
import json
import shutil
from pathlib import Path

# --- CONFIGURATION ---
# '.' ka matlab hai current folder (Desktop/allimages)
root_dir = '.' 
output_folder = 'Skin_Dataset_Final'
json_files = ['finetune_with_convo_5percls.json', 'test.json', 'MCQ-Json.json']

categories = ['dermatitis', 'psoriasis', 'melanoma', 'basal cell carcinoma', 
              'actinic keratosis', 'seborrheic keratosis', 'lichen planus', 'rosacea']

# Naye folders banana
for cat in categories:
    os.makedirs(os.path.join(output_folder, cat.replace(" ", "_")), exist_ok=True)

print("--- Data Scanning Shuru ---")

# Pehle sari images ki ek list bana lete hain (taaki dhoondne mein asani ho)
all_files_map = {}
for path in Path(root_dir).rglob('*.*'): # Har sub-folder mein check karega
    if path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
        all_files_map[path.name] = str(path)

print(f"Total images mili folder mein: {len(all_files_map)}")

count = 0
for file_name in json_files:
    if os.path.exists(file_name):
        print(f"Reading JSON: {file_name}")
        with open(file_name, 'r') as f:
            data = json.load(f)
            for entry in data:
                img_name = entry['image']
                content = entry['conversations'][1]['value'].lower()
                
                # Check agar image hamari list mein hai
                if img_name in all_files_map:
                    for cat in categories:
                        if cat in content:
                            src_path = all_files_map[img_name]
                            dest_path = os.path.join(output_folder, cat.replace(" ", "_"), img_name)
                            shutil.copy(src_path, dest_path)
                            count += 1
                            break

print(f"\n--- Result ---")
print(f"Total Sorted Images: {count}")
print(f"Data folder yahan check karein: {os.path.abspath(output_folder)}")