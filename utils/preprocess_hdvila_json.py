import json
from datasets import load_dataset
import os 

# Load dataset from Hugging Face
dataset = load_dataset("TempoFunk/hdvila-100M")

# Merge clips by video_id
merged_data = {}

for item in dataset['train']:
    video_id = item['video_id']
    
    if video_id not in merged_data:
        merged_data[video_id] = {
            'video_id': video_id,
            'url': item['url'],
            'clip': []
        }

    merged_data[video_id]['clip'].append({
        'clip_id': item['clip_id'],
        'span': [item['span_start'], item['span_end']],
        'caption': item['caption']
    })

# Save merged data to JSON Lines format
with open('video_datasets/HD-VILA/hdvila/merged_dataset.jsonl', 'w', encoding='utf-8') as f:
    for video_data in merged_data.values():
        json_line = json.dumps(video_data, ensure_ascii=False)
        f.write(json_line + '\n')

print(f"Merging completed. Wrote {len(merged_data)} lines to merged_dataset.jsonl.")


import math

def split_jsonl_file(input_path, output_dir, num_parts=10):
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Read all lines (each line is a JSON object)
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    total_lines = len(lines)
    lines_per_file = math.ceil(total_lines / num_parts)

    print(f"Total {total_lines} lines. Splitting into {num_parts} files, ~{lines_per_file} lines each.")

    for i in range(num_parts):
        start = i * lines_per_file
        end = min(start + lines_per_file, total_lines)
        part_lines = lines[start:end]

        output_path = os.path.join(output_dir, f'merged_dataset_part_{i}.jsonl')
        with open(output_path, 'w', encoding='utf-8') as out_file:
            out_file.writelines(part_lines)

        print(f"Wrote {len(part_lines)} lines to {output_path}")

# Example usage
split_jsonl_file(
    input_path='video_datasets/HD-VILA/hdvila/merged_dataset.jsonl',
    output_dir='video_datasets/HD-VILA/hdvila',
    num_parts=10
)