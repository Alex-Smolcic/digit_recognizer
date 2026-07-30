"""Train a simple neural network to classify handwritten digits (MNIST).

Running this script downloads the MNIST dataset, trains a small dense
network for 5 epochs, reports test accuracy, and saves the trained model
to digit_brain.keras for use by the drawing GUI (gui.py).
"""

import tensorflow as tf

MODEL_PATH = "digit_brain.keras"


def prep_data(train_imgs, test_imgs):
    """Scale pixel values from the 0-255 range down to 0-1."""
    return train_imgs / 255.0, test_imgs / 255.0


def create_model():
    """Build the network: flatten the 28x28 image, one hidden layer, softmax output."""
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    return model


def train(model, train_imgs, train_labels, epochs=5):
    """Compile and fit the model on the training set."""
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_imgs, train_labels, epochs=epochs)
    return model


def evaluate(model, test_imgs, test_labels):
    """Report loss and accuracy on the held-out test set."""
    loss, accuracy = model.evaluate(test_imgs, test_labels, verbose=2)
    print(f"\nTest loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")


def main():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = prep_data(x_train, x_test)

    model = create_model()
    model.summary()

    train(model, x_train, y_train)
    evaluate(model, x_test, y_test)

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}. You can now run gui.py.")


if __name__ == "__main__":
    main()
