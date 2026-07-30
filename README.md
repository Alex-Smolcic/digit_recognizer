# Digit Recognizer

![Recognising a hand-drawn 3 at 99% confidence](digit_recognizer_demo2.png)
![The drawing pad, ready for input](digit_recognizer_demo1.png)

A handwritten digit classifier trained on the MNIST dataset, with a Tkinter
drawing pad for testing it interactively. Draw a digit with your mouse and the
model predicts which digit it is, along with a confidence score.

The network is a small Keras Sequential model (Flatten → Dense 128 ReLU →
Dense 10 softmax) that reaches roughly 97-98% accuracy on the MNIST test set
after 5 epochs.

## Requirements

- Python 3.10+
- TensorFlow, NumPy, and Pillow (see `requirements.txt`)
- Tkinter (included with most Python installs; on Debian/Ubuntu run
  `sudo apt install python3-tk` if it's missing)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Train the model (downloads MNIST automatically, takes a minute or two on CPU):

```bash
python digit_recognizer.py
```

This saves the trained model to `digit_brain.keras`. Then launch the drawing
pad:

```bash
python gui.py
```

Draw a digit in the canvas, click **Identify**, and the prediction appears
below the buttons. **Reset** clears the canvas.

## Project structure

| File | Purpose |
|------|---------|
| `digit_recognizer.py` | Loads MNIST, trains the model, saves `digit_brain.keras` |
| `gui.py` | Tkinter app that loads the saved model and classifies drawings |
| `digit_brain.keras` | Pre-trained model weights |

## Notes

- The app crops, scales, and centres your drawing to match MNIST's format,
  so digits are recognised wherever you draw them. A clear, reasonably large
  digit still gives the best results.
