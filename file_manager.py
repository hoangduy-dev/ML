import os
import sys
import glob

CHUNK_SIZE = 90 * 1024 * 1024  # 90MB to be safe for GitHub 100MB limit

def split_file(file_path):
    if not os.path.isfile(file_path):
        print(f"File not found: {file_path}")
        return

    file_size = os.path.getsize(file_path)
    if file_size <= CHUNK_SIZE:
        print(f"File {file_path} is smaller than chunk size, no need to split.")
        return

    base_name = os.path.basename(file_path)
    part_num = 1
    
    print(f"Splitting {file_path} ({file_size / (1024*1024):.2f} MB)...")
    
    with open(file_path, 'rb') as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            
            part_name = f"{base_name}.part{part_num:03d}"
            with open(part_name, 'wb') as part_file:
                part_file.write(chunk)
            
            print(f"Created {part_name}")
            part_num += 1
            
    print("Splitting complete.")
    print("IMPORTANT: Add the original file to .gitignore to avoid pushing it!")

def merge_files(pattern):
    parts = sorted(glob.glob(f"{pattern}.part*"))
    if not parts:
        print(f"No parts found for pattern: {pattern}.part*")
        return

    output_file = pattern
    if os.path.exists(output_file):
        print(f"Output file {output_file} already exists. Skipping merge to avoid overwrite.")
        return

    print(f"Merging {len(parts)} parts into {output_file}...")
    
    with open(output_file, 'wb') as outfile:
        for part in parts:
            print(f"Reading {part}...")
            with open(part, 'rb') as infile:
                outfile.write(infile.read())
    
    print("Merge complete.")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage:")
        print("  Split: python file_manager.py split <file_path>")
        print("  Merge: python file_manager.py merge <original_file_name>")
        sys.exit(1)

    action = sys.argv[1]
    target = sys.argv[2]

    if action == "split":
        split_file(target)
    elif action == "merge":
        merge_files(target)
    else:
        print("Invalid action. Use 'split' or 'merge'.")
