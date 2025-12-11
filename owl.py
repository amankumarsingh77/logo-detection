"""
Logo Detection and Matching with OWL-ViT and XFeat

This script detects logos in images using OWL-ViT and matches them against a reference logo
using XFeat feature matching (CVPR 2024). XFeat is required for this script to work.

XFeat Installation:
-------------------
1. Clone the repository:
   git clone https://github.com/verlab/accelerated_features.git
   cd accelerated_features

2. Install dependencies:
   pip install torch opencv-python

3. Run this script from the accelerated_features directory, or add it to your PYTHONPATH
"""

import os
from PIL import Image, ImageDraw, ImageFont
import torch
import cv2
import numpy as np

from transformers import OwlViTProcessor, OwlViTForObjectDetection

# Try to import XFeat for feature matching
try:
    from modules.xfeat import XFeat
    XFEAT_AVAILABLE = True
    # Initialize XFeat model once globally
    xfeat_model = XFeat()
    print("XFeat loaded successfully")
except ImportError:
    XFEAT_AVAILABLE = False
    xfeat_model = None
    print("ERROR: XFeat not installed. This script requires XFeat to work.")
    print("Install from: https://github.com/verlab/accelerated_features")

# Load model and processor
processor = OwlViTProcessor.from_pretrained("google/owlvit-large-patch14")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-large-patch14")


def match_features(crop_image, logo_image):
    """
    Compare cropped region with logo using XFeat feature matching
    Returns a similarity score between 0 and 1 (higher is better)
    """
    if not XFEAT_AVAILABLE:
        raise RuntimeError("XFeat is not available. Please install it from: https://github.com/verlab/accelerated_features")

    # Convert PIL to OpenCV format
    crop_cv = cv2.cvtColor(np.array(crop_image), cv2.COLOR_RGB2BGR)
    logo_cv = cv2.cvtColor(np.array(logo_image), cv2.COLOR_RGB2BGR)

    try:
        # Convert images to RGB and normalize to [0, 1]
        crop_rgb = cv2.cvtColor(crop_cv, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        logo_rgb = cv2.cvtColor(logo_cv, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Convert to torch tensors [1, 3, H, W]
        crop_tensor = torch.from_numpy(crop_rgb).permute(2, 0, 1).unsqueeze(0)
        logo_tensor = torch.from_numpy(logo_rgb).permute(2, 0, 1).unsqueeze(0)

        # Extract features using XFeat
        with torch.no_grad():
            # detectAndCompute returns List[Dict] with keys: 'keypoints', 'scores', 'descriptors'
            crop_out = xfeat_model.detectAndCompute(crop_tensor, top_k=2048)
            logo_out = xfeat_model.detectAndCompute(logo_tensor, top_k=2048)

        # Get descriptors from first batch element
        crop_desc = crop_out[0]['descriptors']  # [N, 64]
        logo_desc = logo_out[0]['descriptors']  # [M, 64]

        if crop_desc is None or logo_desc is None or len(crop_desc) == 0 or len(logo_desc) == 0:
            print(f"    Warning: No features detected in one or both images")
            return 0.0

        # Compute similarity matrix using cosine similarity
        # XFeat descriptors are already normalized
        similarity_matrix = torch.mm(crop_desc, logo_desc.t())  # [N, M]

        # For each crop descriptor, find best match in logo
        max_similarities, _ = torch.max(similarity_matrix, dim=1)

        # Apply threshold for good matches (similarity > 0.7)
        good_matches = (max_similarities > 0.7).sum().item()
        total_crop_features = len(crop_desc)

        # Calculate match ratio
        if total_crop_features > 0:
            match_ratio = good_matches / total_crop_features
            return match_ratio
        else:
            return 0.0

    except Exception as e:
        print(f"    XFeat matching error: {e}")
        return 0.0


def process_with_logo_matching(frame_image_path, logo_image_path, output_path, debug_folder="debug_crops"):
    """
    Process frame image and match detected bounding boxes with logo
    Returns image with only the best matching bounding box

    Args:
        frame_image_path: Path to input image
        logo_image_path: Path to reference logo
        output_path: Path to save final output
        debug_folder: Folder to save cropped regions for debugging
    """
    print(f"\nProcessing frame: {frame_image_path}")
    print(f"Logo reference: {logo_image_path}")

    # Create debug folder
    os.makedirs(debug_folder, exist_ok=True)

    try:
        # Load frame image
        frame_image = Image.open(frame_image_path)

        # Convert to RGB if needed
        if frame_image.mode != "RGB":
            if frame_image.mode == "RGBA":
                background = Image.new("RGB", frame_image.size, (255, 255, 255))
                background.paste(frame_image, mask=frame_image.split()[-1])
                frame_image = background
            else:
                frame_image = frame_image.convert("RGB")

        # Load logo image
        logo_image = Image.open(logo_image_path)
        if logo_image.mode != "RGB":
            if logo_image.mode == "RGBA":
                background = Image.new("RGB", logo_image.size, (255, 255, 255))
                background.paste(logo_image, mask=logo_image.split()[-1])
                logo_image = background
            else:
                logo_image = logo_image.convert("RGB")

    except Exception as e:
        print(f"  Error loading images: {e}")
        return

    # Detect logos in frame
    texts = [["detect hyundai logo"]]
    inputs = processor(text=texts, images=frame_image, return_tensors="pt")

    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)

    # Target image sizes (height, width) to rescale box predictions
    target_sizes = torch.Tensor([frame_image.size[::-1]])
    results = processor.post_process_object_detection(
        outputs=outputs, threshold=0.1, target_sizes=target_sizes
    )

    # Get predictions
    i = 0
    boxes, scores, _ = (
        results[i]["boxes"],
        results[i]["scores"],
        results[i]["labels"],
    )

    if len(boxes) == 0:
        print("  No detections found!")
        return

    print(f"  Found {len(boxes)} detections")

    # Feature match each bounding box with logo
    best_score = -1
    best_box = None
    best_detection_score = None
    all_crops = []  # Store all crops for grid visualization

    for idx, (box, score) in enumerate(zip(boxes, scores)):
        box_coords = [int(round(i)) for i in box.tolist()]
        x1, y1, x2, y2 = box_coords

        # Ensure coordinates are within image bounds
        img_width, img_height = frame_image.size
        x1 = max(0, min(x1, img_width - 1))
        y1 = max(0, min(y1, img_height - 1))
        x2 = max(0, min(x2, img_width))
        y2 = max(0, min(y2, img_height))

        # Skip if box is invalid (too small or inverted)
        if x2 <= x1 or y2 <= y1 or (x2 - x1) < 10 or (y2 - y1) < 10:
            print(f"  Box {idx+1}: Skipped (invalid dimensions)")
            continue

        # Update box_coords with clamped values
        box_coords = [x1, y1, x2, y2]

        # Crop the bounding box region
        crop = frame_image.crop((x1, y1, x2, y2))

        # Match with logo
        match_score = match_features(crop, logo_image)

        print(f"  Box {idx+1}: Detection confidence={round(score.item(), 3)}, Feature match score={round(match_score, 3)}")

        # Save cropped region for debugging
        crop_filename = f"box_{idx+1}_conf_{round(score.item(), 3)}_match_{round(match_score, 3)}.jpg"
        crop_path = os.path.join(debug_folder, crop_filename)
        crop.save(crop_path)
        print(f"    Saved crop: {crop_path}")

        # Store crop info for grid visualization
        all_crops.append({
            'crop': crop.copy(),
            'idx': idx + 1,
            'match_score': match_score,
            'conf_score': score.item()
        })

        # Keep track of best match
        if match_score > best_score:
            best_score = match_score
            best_box = box_coords
            best_detection_score = score.item()

    # Create grid visualization of all crops
    if len(all_crops) > 0:
        # Calculate grid dimensions
        n_crops = len(all_crops)
        cols = min(3, n_crops)  # Max 3 columns
        rows = (n_crops + cols - 1) // cols

        # Find max dimensions
        max_h = max(c['crop'].size[1] for c in all_crops)
        max_w = max(c['crop'].size[0] for c in all_crops)
        cell_h = max_h + 80  # Extra space for labels
        cell_w = max_w + 20

        # Create grid image
        grid_img = Image.new('RGB', (cols * cell_w, rows * cell_h), 'white')
        draw_grid = ImageDraw.Draw(grid_img)

        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except:
            font = ImageFont.load_default()

        # Place crops in grid
        for i, crop_info in enumerate(all_crops):
            row = i // cols
            col = i % cols
            x = col * cell_w + 10
            y = row * cell_h + 10

            # Paste crop
            grid_img.paste(crop_info['crop'], (x, y))

            # Add labels
            label_y = y + crop_info['crop'].size[1] + 5
            is_best = (crop_info['match_score'] == best_score)
            color = "green" if is_best else "black"
            marker = " ★ WINNER" if is_best else ""

            draw_grid.text((x, label_y), f"Box #{crop_info['idx']}{marker}", fill=color, font=font)
            draw_grid.text((x, label_y + 18), f"Match: {round(crop_info['match_score'], 3)}", fill=color, font=font)
            draw_grid.text((x, label_y + 36), f"Conf: {round(crop_info['conf_score'], 3)}", fill=color, font=font)

        grid_path = os.path.join(debug_folder, "all_detections_grid.jpg")
        grid_img.save(grid_path)
        print(f"  Saved grid visualization: {grid_path}")

    # Draw only the winning bounding box
    if best_box is not None:
        draw_image = frame_image.copy()
        draw = ImageDraw.Draw(draw_image)

        # Try to load font
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()

        # Draw bounding box
        draw.rectangle(best_box, outline="red", width=3)

        # Add labels
        text_label = f"Match: {round(best_score, 3)} | Conf: {round(best_detection_score, 3)}"
        draw.text((best_box[0], best_box[1] - 25), text_label, fill="red", font=font)

        # Save output image
        draw_image.save(output_path)

        # Create side-by-side comparison of best match with reference logo
        best_crop = frame_image.crop(tuple(best_box))
        logo_resized = logo_image.copy()

        # Resize logo to match crop height for comparison
        crop_h = best_crop.size[1]
        logo_aspect = logo_image.size[0] / logo_image.size[1]
        logo_resized = logo_resized.resize((int(crop_h * logo_aspect), crop_h), Image.Resampling.LANCZOS)

        # Create comparison image
        comparison_width = best_crop.size[0] + logo_resized.size[0] + 30
        comparison_height = max(best_crop.size[1], logo_resized.size[1]) + 60
        comparison_img = Image.new('RGB', (comparison_width, comparison_height), 'white')

        # Paste images
        comparison_img.paste(best_crop, (10, 40))
        comparison_img.paste(logo_resized, (best_crop.size[0] + 20, 40))

        # Add labels
        draw_comp = ImageDraw.Draw(comparison_img)
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()

        draw_comp.text((10, 10), "Detected", fill="black", font=font)
        draw_comp.text((best_crop.size[0] + 20, 10), "Reference Logo", fill="black", font=font)
        draw_comp.text((10, comparison_height - 25), f"Match Score: {round(best_score, 3)}", fill="green", font=font)

        comparison_path = os.path.join(debug_folder, "best_match_comparison.jpg")
        comparison_img.save(comparison_path)

        print(f"\n  Best match found!")
        print(f"  Feature match score: {round(best_score, 3)}")
        print(f"  Detection confidence: {round(best_detection_score, 3)}")
        print(f"  Bounding box: {best_box}")
        print(f"  Saved output: {output_path}")
        print(f"  Saved comparison: {comparison_path}")
        print(f"  All crops saved in: {debug_folder}/")
    else:
        print("  No valid matches found!")


if __name__ == "__main__":
    # Configuration
    frame_image_path = "/media/aman/New Volume/vertexcover/try-models/dataset/hyundai.png"  # Path to the frame/image to analyze
    logo_image_path = "/media/aman/New Volume/vertexcover/try-models/dataset/logos/hyundai.png"  # Path to the reference logo
    output_path = "output_best_match.jpg"  # Output image path

    # Process with logo matching
    process_with_logo_matching(frame_image_path, logo_image_path, output_path, "demo_ouput")
