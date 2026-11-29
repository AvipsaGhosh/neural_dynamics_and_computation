import os
import glob
import openneuro

os.makedirs('./ds007216', exist_ok=True)

# 1. Fetching only tiny metadata/JSON files first to see exact subject & task names
openneuro.download(
    dataset='ds007216',
    target_dir='./ds007216',
    include=['*.json', '*.tsv']
)

# Inspect what subject folders exist
sub_folders = sorted(glob.glob('./ds007216/sub-*'))
print("Found subjects:", [os.path.basename(s) for s in sub_folders[:5]])

first_sub = os.path.basename(sub_folders[0])
sample_files = sorted(glob.glob(f'./ds007216/{first_sub}/**/*', recursive=True))
print(f"Sample structure inside {first_sub}:")
for f in sample_files[:15]:
    print(" ", f)
