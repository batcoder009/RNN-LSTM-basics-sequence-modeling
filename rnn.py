import tensorflow as tf
import numpy as np

X = []
y = []

for i in range(1,100):
  X.append([i,i+1,i+2])
  y.append(i+3)

X = np.array(X)
y = np.array(y)

X = X.reshape(X.shape[0],X.shape[1],1)
print("Input data shape:",X.shape)
rnn_model = tf.keras.Sequential(
    [
        tf.keras.layers.SimpleRNN(10,input_shape=(3,1)),
        tf.keras.layers.Dense(1)
    ]
)

rnn_model.compile(loss="mean_squared_error",optimizer="adam")
print('\n RNN MODEL SUMMARY')
rnn_model.summary()

rnn_model.fit(
    X,
    y,
    epochs=200,           
    verbose=0             )

test_input = np.array([[10, 11, 12]])
test_input = test_input.reshape(1, 3, 1)

rnn_prediction = rnn_model.predict(test_input)

print("\nRNN TEST")
print("Input sequence:", test_input.flatten())
print("Predicted next number:", rnn_prediction[0][0])

