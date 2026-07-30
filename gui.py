"""Tkinter drawing pad for testing the trained digit classifier.

Draw a digit with the mouse, click "Identify" and the model trained by
digit_recognizer.py predicts which digit it is. Run digit_recognizer.py
first to create digit_brain.keras.
"""

import os
import sys

import numpy as np
import tensorflow as tf
import tkinter as tk
from PIL import Image, ImageChops, ImageDraw, ImageOps

MODEL_PATH = "digit_brain.keras"
CANVAS_SIZE = 300
BRUSH_RADIUS = 11

# "Slate & Steel" colour theme
BG_COLOR = "#2C3E50"
CANVAS_COLOR = "#ECF0F1"
BTN_COLOR = "#34495E"
TXT_COLOR = "#ECF0F1"
ACCENT_COLOR = "#3498DB"


class DigitRecognizerApp:
    def __init__(self, model):
        self.model = model

        self.window = tk.Tk()
        self.window.title("Digit Recognizer")
        self.window.configure(bg=BG_COLOR)

        # Off-screen copy of the drawing, used as model input.
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), "white")
        self.draw = ImageDraw.Draw(self.image)

        self._build_widgets()

    def _build_widgets(self):
        header = tk.Label(self.window, text="Draw a digit (0-9) below:",
                          font=("Consolas", 14), bg=BG_COLOR, fg=TXT_COLOR)
        header.pack(pady=10)

        self.canvas = tk.Canvas(self.window, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg=CANVAS_COLOR, cursor="crosshair")
        self.canvas.pack(pady=10, padx=10)
        self.canvas.bind("<B1-Motion>", self.paint)

        controls = tk.Frame(self.window, bg=BG_COLOR)
        controls.pack(pady=10)

        tk.Button(controls, text="Identify", command=self.predict,
                  bg=ACCENT_COLOR, fg="white", font=("Arial", 10, "bold"),
                  width=15, height=2).pack(side=tk.LEFT, padx=10)

        tk.Button(controls, text="Reset", command=self.clear,
                  bg=BTN_COLOR, fg="white", font=("Arial", 10, "bold"),
                  width=10, height=2).pack(side=tk.LEFT, padx=10)

        self.status = tk.Label(self.window, text="Waiting for input...",
                               font=("Consolas", 12), bg=BG_COLOR, fg=TXT_COLOR)
        self.status.pack(pady=20)

    def paint(self, event):
        """Draw on both the visible canvas and the off-screen image."""
        x1, y1 = event.x - BRUSH_RADIUS, event.y - BRUSH_RADIUS
        x2, y2 = event.x + BRUSH_RADIUS, event.y + BRUSH_RADIUS
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", width=0)
        self.draw.ellipse([x1, y1, x2, y2], fill="black")

    def preprocess(self):
        """Convert the drawing into MNIST's format for the model.

        MNIST digits aren't just shrunk photos of the whole page: each digit
        is cropped out, scaled to fit a 20x20 box, and centred by its centre
        of mass inside a 28x28 field. Reproducing that here (instead of naively
        resizing the entire canvas) is what makes recognition reliable no matter
        where or how large the digit is drawn. Returns a (1, 28, 28) array, or
        None if the canvas is blank.
        """
        # Strokes are black (0) on white (255); invert so the digit is white on black.
        inverted = ImageOps.invert(self.image)

        bbox = inverted.getbbox()
        if bbox is None:
            return None  # nothing drawn

        # Crop to just the digit, then scale it to fit a 20x20 box (keeping shape).
        digit = inverted.crop(bbox)
        w, h = digit.size
        scale = 20.0 / max(w, h)
        digit = digit.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                             Image.LANCZOS)

        # Paste the scaled digit into the middle of a blank 28x28 canvas.
        canvas = Image.new("L", (28, 28), 0)
        cw, ch = digit.size
        canvas.paste(digit, ((28 - cw) // 2, (28 - ch) // 2))

        # Shift so the centre of mass sits at the centre, matching MNIST.
        arr = np.array(canvas, dtype=float)
        total = arr.sum()
        if total > 0:
            ys, xs = np.nonzero(arr)
            cx = (xs * arr[ys, xs]).sum() / total
            cy = (ys * arr[ys, xs]).sum() / total
            canvas = ImageChops.offset(canvas, int(round(14 - cx)), int(round(14 - cy)))

        return (np.array(canvas) / 255.0).reshape(1, 28, 28)

    def predict(self):
        """Run the current drawing through the model and show the result."""
        arr = self.preprocess()
        if arr is None:
            self.status.config(text="Draw a digit first (0-9).")
            return

        prediction = self.model.predict(arr, verbose=0)
        digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction)) * 100
        self.status.config(text=f"{confidence:.1f}% sure that's a {digit}")

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle((0, 0, CANVAS_SIZE, CANVAS_SIZE), fill="white")
        self.status.config(text="Canvas cleared. Draw a digit (0-9).")

    def run(self):
        self.window.mainloop()


def main():
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"Model file '{MODEL_PATH}' not found. Run digit_recognizer.py first.")

    model = tf.keras.models.load_model(MODEL_PATH)
    DigitRecognizerApp(model).run()


if __name__ == "__main__":
    main()