import numpy as np
import pickle
from cnn_model import Conv3x3, MaxPool2, Softmax
from data_preprocessing import load_and_preprocess_data

X_train, X_test, y_train, y_test = load_and_preprocess_data()

conv = Conv3x3(8)
pool = MaxPool2()
softmax = Softmax(3 * 3 * 8, 10)


def forward(image, label):
    out = conv.forward((image))
    out = pool.forward(out)
    out = softmax.forward(out)

    loss = -np.log(out[label])
    acc = 1 if np.argmax(out) == label else 0

    return out, loss, acc


def train(image, label, lr=0.005):
    out, loss, acc = forward(image, label)

    gradient = np.zeros(10)
    gradient[label] = -1 / out[label]

    gradient = softmax.backward(gradient, lr)
    gradient = pool.backward(gradient, lr)
    gradient = conv.backward(gradient, lr)

    return loss, acc


print("Training started...")
epochs = 3
for epoch in range(epochs):
    print(f'Epoch {epoch + 1}')

    permutation = np.random.permutation(len(X_train))
    X_train = X_train[permutation]
    y_train = y_train[permutation]

    loss = 0
    num_correct = 0

    for i, (im, label) in enumerate(zip(X_train, y_train)):
        if i % 100 == 0:
            print(f'Step {i} | Average Loss {loss / 100:.3f} | Accuracy: {num_correct}%')
            loss = 0
            num_correct = 0

        l, acc = train(im, label)
        loss += l
        num_correct += acc

model_data = {
    "conv_filters": conv.filters,
    "softmax_weights": softmax.weights,
    "softmax_biases": softmax.biases
}

with open('model.pkl', 'wb') as f:
    pickle.dump(model_data, f)