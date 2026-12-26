# Author: Adnan
"""Optional live webcam demo for Sign Language MNIST (defaults to frozen deep_cnn).

Uses a fixed square ROI box, smooths softmax probabilities across recent frames,
and mirrors only the display (never the model input, since training used no
horizontal flips).

Note: Requires `opencv-python` (`pip install opencv-python`).

Author: Adnan
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.common import DEVICE, LETTERS, MODELS_DIR, NUM_CLASSES
from src.deep_cnn import DeepCNN


def load_deep_cnn(weights_path: Path) -> DeepCNN:
    """Load the frozen DeepCNN checkpoint for live inference.

    Author: Adnan
    """
    model = DeepCNN(dropout=0.4, num_classes=NUM_CLASSES).to(DEVICE)
    state = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def preprocess_roi(roi_bgr: np.ndarray, cv2_mod, use_blur: bool = True) -> tuple[torch.Tensor, np.ndarray]:
    """Convert a BGR ROI crop to a (1, 1, 28, 28) float32 tensor in [0, 1].

    Author: Adnan
    """
    gray = cv2_mod.cvtColor(roi_bgr, cv2_mod.COLOR_BGR2GRAY)
    if use_blur:
        gray = cv2_mod.GaussianBlur(gray, (5, 5), 0)
    small = cv2_mod.resize(gray, (28, 28), interpolation=cv2_mod.INTER_AREA)
    tensor = torch.from_numpy(small).unsqueeze(0).unsqueeze(0).float().div(255.0).to(DEVICE)
    return tensor, small


def run_demo(camera: int = 0, smooth_frames: int = 8, roi_size: int = 260, weights: Path = MODELS_DIR / "deep_cnn.pt") -> None:
    """Run live webcam sign classification loop until 'q' is pressed.

    Author: Adnan
    """
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit(
            "opencv-python is not installed. Run:\n  .venv\\Scripts\\pip install opencv-python"
        ) from exc

    if not weights.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights}")

    model = load_deep_cnn(weights)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera}.")

    prob_window: deque[np.ndarray] = deque(maxlen=max(1, smooth_frames))
    mirror_display = True
    use_blur = True

    print(f"[webcam_demo] Using {weights.name} on {DEVICE}. Controls: q=quit, m=mirror display, b=toggle blur")
    print("[webcam_demo] Note: J and Z are excluded (motion letters). Use a plain background & even lighting.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            h, w = frame.shape[:2]
            side = min(roi_size, h - 20, w - 20)
            x1 = (w - side) // 2
            y1 = (h - side) // 2
            x2 = x1 + side
            y2 = y1 + side

            # Crop BEFORE any display mirroring (model trained without horizontal flips)
            roi = frame[y1:y2, x1:x2]
            x_tensor, small_28 = preprocess_roi(roi, cv2, use_blur=use_blur)

            with torch.no_grad():
                probs = F.softmax(model(x_tensor), dim=1)[0].cpu().numpy()

            prob_window.append(probs)
            avg_probs = np.mean(prob_window, axis=0)
            pred_idx = int(np.argmax(avg_probs))
            pred_letter = LETTERS[pred_idx]
            conf = float(avg_probs[pred_idx])

            display = frame.copy()
            if mirror_display:
                display = cv2.flip(display, 1)
                dx1, dx2 = w - x2, w - x1
            else:
                dx1, dx2 = x1, x2

            color = (0, 200, 0) if conf >= 0.7 else (0, 165, 255)
            cv2.rectangle(display, (dx1, y1), (dx2, y2), color, 2)
            label = f"{pred_letter}  {conf * 100:.1f}%"
            cv2.putText(
                display,
                label,
                (dx1, max(30, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                color,
                2,
            )

            # Show enlarged 28x28 grayscale preview in top-left corner
            preview = cv2.resize(small_28, (112, 112), interpolation=cv2.INTER_NEAREST)
            preview_bgr = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
            display[10:122, 10:122] = preview_bgr
            cv2.rectangle(display, (10, 10), (122, 122), (255, 255, 255), 1)

            status = f"blur:{'on' if use_blur else 'off'}  mirror:{'on' if mirror_display else 'off'}  [q:quit b:blur m:mirror]"
            cv2.putText(display, status, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)

            cv2.imshow("Sign Language Detector (DeepCNN)", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                mirror_display = not mirror_display
            if key == ord("b"):
                use_blur = not use_blur
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    """CLI entry point for the webcam demo.

    Author: Adnan
    """
    parser = argparse.ArgumentParser(description="Live webcam demo using frozen models/deep_cnn.pt.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0).")
    parser.add_argument("--smooth", type=int, default=8, help="Frames to average softmax probabilities (default: 8).")
    parser.add_argument("--roi-size", type=int, default=260, help="Square ROI side length in pixels (default: 260).")
    parser.add_argument(
        "--weights",
        type=Path,
        default=MODELS_DIR / "deep_cnn.pt",
        help="Path to deep_cnn.pt checkpoint.",
    )
    args = parser.parse_args()
    run_demo(camera=args.camera, smooth_frames=args.smooth, roi_size=args.roi_size, weights=args.weights)


if __name__ == "__main__":
    main()
