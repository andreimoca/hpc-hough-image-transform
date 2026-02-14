
import sys
import struct
import math
import glob
import os

def read_pgm(filename):
    try:
        with open(filename, 'rb') as f:
            header = f.read(2).decode('ascii')
            if header != 'P5':
                return None
            
            # Skip whitespace/comments
            def get_word():
                word = []
                while True:
                    char = f.read(1)
                    if not char: break
                    if char.isspace():
                        if word: 
                            break # Found a word
                        else:
                            continue # Skip leading space
                    elif char == b'#': # Comment
                        while True:
                            c = f.read(1)
                            if c == b'\n' or not c: break
                    else:
                        word.append(char)
                return b''.join(word).decode('ascii')

            width = int(get_word())
            height = int(get_word())
            maxval = int(get_word())

            data = f.read()
            return width, height, data, list(struct.unpack(f'{len(data)}B', data))
    except Exception as e:
        print(f"Error reading {filename}: {e}")
        return None

def compare_images(ref_name, ref_data, target_name, target_data, width, height):
    if len(ref_data) != len(target_data):
        print(f"  [FAIL] Size mismatch: {ref_name} vs {target_name}")
        return False
    
    diff_count = 0
    max_diff = 0
    mse = 0.0
    
    for i in range(len(ref_data)):
        diff = abs(ref_data[i] - target_data[i])
        if diff > 0:
            diff_count += 1
            max_diff = max(max_diff, diff)
            mse += diff * diff
            
    mse /= len(ref_data)
    
    # Tolerances
    # OpenCL vs CPU floating point can cause minor off-by-one errors in rounding
    # accumulating to slightly different bins or intensities.
    # We accept a small MSE.
    
    is_ok = mse < 5.0 # Arbitrary tolerance for floating point diffs
    
    status = "[PASS]" if is_ok else "[FAIL]"
    print(f"  {status} {target_name} vs {ref_name}: MSE={mse:.4f}, MaxDiff={max_diff}, DiffPixels={diff_count}")
    return is_ok

def main():
    # 1. Identify groups of files
    # We look for patterns like: output_*.pgm or out_*_*.pgm
    # We want to group by "Input Source".
    
    # Map: BaseName -> { 'threads': file, 'mpi': file, 'opencl': file, 'serial': file }
    groups = {}
    
    files = glob.glob("images/*.pgm")
    for f in files:
        basename = os.path.basename(f)
        if "_serial" in basename:
            key = basename.replace("_serial.pgm", "")
            if key not in groups: groups[key] = {}
            groups[key]['serial'] = f
        elif "_threads" in basename: # Catch _threads and _threads8
            if "threads8" in basename:
                 key = basename.replace("_threads8.pgm", "")
                 if key not in groups: groups[key] = {}
                 groups[key]['threads8'] = f
            else:
                 key = basename.replace("_threads.pgm", "")
                 if key not in groups: groups[key] = {}
                 groups[key]['threads'] = f
        elif "_mpi" in basename:
            key = basename.replace("_mpi.pgm", "")
            if key not in groups: groups[key] = {}
            groups[key]['mpi'] = f
        elif "_opencl" in basename:
            key = basename.replace("_opencl.pgm", "")
            if key not in groups: groups[key] = {}
            groups[key]['opencl'] = f
            
    # 2. Process each group
    for key, variants in groups.items():
        print(f"\nEvaluating Set: {key}")
        
        # Determine Reference (prefer Serial, then Threads)
        ref_variant = 'serial' if 'serial' in variants else ('threads' if 'threads' in variants else None)
        
        if not ref_variant:
            print("  Skipping: No serial or threads reference found.")
            continue
            
        ref_file = variants[ref_variant]
        res = read_pgm(ref_file)
        if not res: continue
        w, h, raw, ref_pixels = res
        
        print(f"  Reference: {ref_file} ({w}x{h})")
        
        # Compare others to reference
        all_passed = True
        for v_name, v_file in variants.items():
            if v_name == ref_variant: continue
            
            res2 = read_pgm(v_file)
            if not res2:
                print(f"  [ERR] Could not read {v_file}")
                all_passed = False
                continue
                
            w2, h2, _, pixels = res2
            if w != w2 or h != h2:
                print(f"  [FAIL] Dimension mismatch {v_file}")
                all_passed = False
                continue
                
            if not compare_images(ref_file, ref_pixels, v_file, pixels, w, h):
                all_passed = False
        
        if all_passed:
            print("  -> All implementations match.")
        else:
            print("  -> DISCREPANCIES FOUND.")

if __name__ == "__main__":
    main()
