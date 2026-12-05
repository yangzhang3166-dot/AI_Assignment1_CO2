"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Hand gesture controls using images or a webcam

@author: CO2 (100564748, 100564746, 100564744, and 100564727)
@date:   25/11/2026
"""

import argparse
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent


class GesturePlayer:

    def __init__(self, source="image", model_path=None, landmarker_path=None,
                 camera_index=0):
        if source not in ("image", "camera"):
            raise ValueError("source must be 'image' or 'camera'.")

        from landmark_extraction import LandmarkExtractor
        from preprocessing import load_model, predict_model

        self.source = source
        self.camera_index = camera_index
        self.bundle = load_model(model_path or PROJECT_DIR / "models/best_model.pkl")
        self.predict_model = predict_model
        self._detector_context = LandmarkExtractor(
            model_path=landmarker_path or PROJECT_DIR / "models/hand_landmarker.task"
        )
        self.detector = self._detector_context.__enter__()
        self.camera = None
        self.cv2 = None
        self.window_name = "Hinger: right hand in the square, SPACE to capture"
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.camera is not None:
            self.camera.release()
        if self.cv2 is not None:
            try:
                self.cv2.destroyWindow(self.window_name)
            except self.cv2.error:
                pass  # The player may already have closed the preview window.
        self._detector_context.__exit__(None, None, None)

    @staticmethod
    def _confirm_resignation():
        answer = input("Z ends the game and you lose. Resign? [y/N]: ")
        return answer.strip().lower() in ("y", "yes")

    def _image_landmarks(self):
        answer = input("Image path, or :quit to resign: ").strip()
        if answer.lower() == ":quit":
            return "Z" if self._confirm_resignation() else None
        if not answer:
            return None
        image_path = Path(answer.strip("\"'")).expanduser()
        if not image_path.is_file():
            print("Image not found. Enter the full path to a hand photograph.")
            return None
        try:
            return self.detector.extract_file(image_path)
        except (OSError, ValueError) as error:
            print(f"Could not read that image: {error}")
            return None

    def _camera_landmarks(self):
        if self.cv2 is None:
            try:
                import cv2
            except ImportError as error:
                raise RuntimeError(
                    "Camera mode needs OpenCV. Install requirements.txt first."
                ) from error
            self.cv2 = cv2
        cv2 = self.cv2
        if self.camera is None:
            self.camera = cv2.VideoCapture(self.camera_index)
        if not self.camera.isOpened():
            raise RuntimeError(
                "Could not open the camera. Check camera access or use --source image."
            )

        print("Centre your right hand inside the square against a light background.")
        print("SPACE or ENTER takes a snapshot. Q or ESC cancels the preview.")
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        while True:
            success, frame = self.camera.read()
            if not success:
                raise RuntimeError("The camera could not supply an image.")

            height, width = frame.shape[:2]
            side = min(height, width)
            left = (width - side) // 2
            top = (height - side) // 2
            preview = frame.copy()
            cv2.rectangle(preview, (left, top),
                          (left + side - 1, top + side - 1), (0, 255, 0), 2)
            cv2.imshow(self.window_name, preview)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                cv2.destroyWindow(self.window_name)
                return None
            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key in (32, 10, 13):
                crop = frame[top:top + side, left:left + side]
                crop = cv2.resize(crop, (256, 256))
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                cv2.destroyWindow(self.window_name)
                return self.detector.extract_rgb(rgb)

    def get_move(self, state=None):
        if self.closed:
            raise RuntimeError("The gesture player has already been closed.")
        while True:
            if self.source == "image":
                landmarks = self._image_landmarks()
                if isinstance(landmarks, str):
                    return landmarks  # Explicitly confirmed :quit command.
            else:
                landmarks = self._camera_landmarks()
                if landmarks is None:
                    answer = input("Preview cancelled. ENTER to retry, :quit to resign: ")
                    if answer.strip().lower() == ":quit" and self._confirm_resignation():
                        return "Z"
                    continue

            if landmarks is None or not any(landmarks):
                print("No hand detected. Try another image or reposition your hand.")
                continue

            try:
                move = str(self.predict_model(self.bundle, [landmarks])[0]).upper()
            except ValueError as error:
                print(f"Unusable hand landmarks: {error}. Try another pose.")
                continue
            if len(move) != 1 or move not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                raise ValueError("The saved model returned a label outside A-Z.")
            if move == "Z":
                print("Recognised Z.")
                if self._confirm_resignation():
                    return move
                continue
            if state is not None and move not in state.legal_moves():
                print(f"Recognised {move}, but that cell is empty. Try another pose.")
                continue

            row, column = divmod(ord(move) - ord("A"), 5)
            answer = input(f"Recognised {move}, cell ({row}, {column}). Use it? [Y/n]: ")
            if answer.strip().lower() in ("", "y", "yes"):
                return move


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("image", "camera"), default="image")
    parser.add_argument("--model", type=Path,
                        default=PROJECT_DIR / "models/best_model.pkl")
    parser.add_argument("--landmarker", type=Path,
                        default=PROJECT_DIR / "models/hand_landmarker.task")
    parser.add_argument("--camera", type=int, default=0, help="Camera device number")
    parser.add_argument("--depth", type=int, default=3, help="Agent search depth")
    args = parser.parse_args()
    if args.camera < 0 or args.depth < 1:
        parser.error("--camera must be non-negative and --depth must be positive.")

    from a1_state import State
    from a2_agent import Agent
    from a3_game import play

    try:
        with GesturePlayer(args.source, args.model, args.landmarker, args.camera) as human:
            state = State([[1] * 5 for _ in range(5)])
            opponent = Agent(depth=args.depth)
            play(state, None, opponent, human_move=human.get_move)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Cannot play gesture game: {error}")
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nGame stopped.")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
