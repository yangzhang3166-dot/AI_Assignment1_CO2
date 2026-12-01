"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a State class for Task 1

@author: CO2 (100564748, 100564746, 100564744, and 100564727)
@date:   25/11/2026
"""

"""Check the image collection and save one labelled row per image."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
from string import ascii_uppercase
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
STUDENT_IDS = ("100564727", "100564746", "100564744", "100564748")
LANDMARK_COLUMNS = [f"{axis}{i}" for i in range(21) for axis in "xyz"]
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


def download_model(path):
    """Download Google's landmark detector, not an ASL classifier or dataset."""
    path = Path(path)
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Finish the request before writing so a failed transfer cannot leave a model.
    with urlopen(MODEL_URL, timeout=60) as response:
        model_bytes = response.read()
    path.write_bytes(model_bytes)
    print(f"Downloaded hand landmark model to {path}")


class LandmarkExtractor:
    """Keep one detector in memory for a complete extraction or game session."""

    def __init__(self, model_path=ROOT / "models/hand_landmarker.task"):
        import mediapipe as mp

        if not Path(model_path).is_file():
            raise FileNotFoundError("Missing hand_landmarker.task. Run "
                                    "python landmark_extraction.py --download-model")
        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def extract_rgb(self, rgb):
        """Return x0,y0,z0,...,x20,y20,z20, or None when no hand is found."""
        import numpy as np

        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(rgb, dtype=np.uint8))
        result = self.detector.detect(image)
        if not result.hand_landmarks:
            return None
        return [value for point in result.hand_landmarks[0]
                for value in (point.x, point.y, point.z)]

    def extract_file(self, path):
        """Load a centred square image without flipping the hand."""
        import numpy as np
        from PIL import Image, ImageOps

        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            if image.width != image.height:
                raise ValueError("Use a square image cropped around the hand.")
            image = image.resize((256, 256))
            return self.extract_rgb(np.asarray(image))

    def close(self):
        """Release the native MediaPipe detector."""
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def check_images(image_dir, allow_partial=False):
    """Validate images; optionally allow an incomplete collection for trial runs."""
    from PIL import Image, ImageOps

    image_dir = Path(image_dir)
    records, errors = [], []
    counts = {(student, sign): 0 for student in STUDENT_IDS for sign in ascii_uppercase}
    used_examples = set()
    pattern = re.compile(r"(\d{9})_([A-Z])_([1-9]\d*)\.jpg")
    for path in sorted(image_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        match = pattern.fullmatch(path.name)
        if (match is None or path.parent.parent != image_dir
                or path.parent.name != match.group(2)):
            errors.append(f"Wrong path/name: {path.relative_to(image_dir)}")
            continue
        student, sign, number = match.groups()
        if student not in STUDENT_IDS:
            errors.append(f"Unknown student ID: {path.name}")
            continue
        key = (student, sign, int(number))
        if key in used_examples:
            errors.append(f"Repeated example number: {path.name}")
            continue
        used_examples.add(key)
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                if image.size != (256, 256):
                    raise ValueError(f"size is {image.size}, expected (256, 256)")
                image.load()
        except (OSError, ValueError) as exc:
            errors.append(f"Cannot use {path.name}: {exc}")
            continue
        counts[(student, sign)] += 1
        records.append((path, student, sign))
    if not records:
        errors.append("No valid images found.")
    for (student, sign), count in counts.items():
        if count != 10 and not allow_partial:
            errors.append(f"{student}, {sign}: {count} images (expected 10)")
    return records, counts, errors


def extract_dataset(records, output, model_path):
    """Keep failed detections as zero vectors, as required by Task 5."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with LandmarkExtractor(model_path) as extractor, output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "split", "student_id", "label", "image_sha256", "detected"]
                        + LANDMARK_COLUMNS)
        for index, (path, student, sign) in enumerate(records, 1):
            split = path.parent.parent.name
            vector = extractor.extract_file(path)
            detected = vector is not None
            if not detected:
                failed += 1
                vector = [0.0] * 63
                print(f"No hand detected: {path.name}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            writer.writerow([f"{split}/{sign}/{path.name}", split, student, sign, digest, int(detected)] + vector)
            if index % 100 == 0:
                print(f"Processed {index}/{len(records)} images")
    print(f"Saved {len(records)} rows to {output}; failed detections: {failed}")


def main():
    """Run image checks, optionally download the detector, then extract features."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "data",
                        help="Root containing train/ and test/ letter folders")
    parser.add_argument("--output", type=Path, default=ROOT / "data/features.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "models/hand_landmarker.task")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--allow-partial", action="store_true",
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.download_model:
        download_model(args.model)
        if not any(args.images.rglob("*.jpg")):
            return
    records = []
    for split in ("train", "test"):
        folder = args.images / split
        if not folder.is_dir():
            parser.error(f"Missing image folder: {folder}")
        rows, _, errors = check_images(folder, allow_partial=True)
        if errors:
            parser.exit(1, f"{folder}: " + "\n".join(errors) + "\n")
        print(f"{split}: {len(rows)} valid images")
        records.extend(rows)
    if not args.check_only:
        extract_dataset(records, args.output, args.model)


if __name__ == "__main__":
    main()
