import numpy as np
import pickle
from cnn_model import Conv3x3, MaxPool2, Softmax
from data_preprocessing import load_and_preprocess_data

_, X_test, _, y_test = load_and_preprocess_data()

with open('model.pkl', 'rb') as f:
    model_data = pickle.load(f)

conv = Conv3x3(8)
conv.filters = model_data["conv_filters"]

pool = MaxPool2()
softmax = Softmax(3 * 3 * 8, 10)
softmax.weights = model_data["softmax_weights"]
softmax.biases = model_data["softmax_biases"]

num_correct = 0
total_samples = len(X_test)

for im, label in zip(X_test, y_test):
    out = conv.forward(im)
    out = pool.forward(out)
    out = softmax.forward(out)

    if np.argmax(out) == label:
        num_correct += 1

accuracy = num_correct / total_samples
print(f"Test Accuracy: {accuracy * 100:.2f}%")