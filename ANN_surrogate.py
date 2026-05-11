import tensorflow as tf
import numpy as np
from sumo_evaluator import min_interval, max_interval

def get_model(d):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(d,)),
        tf.keras.layers.Dense(int(1.5*d), activation='relu'),
    #  tf.keras.layers.Dense(380, input_dim=190, activation='relu'),
        tf.keras.layers.Dense(d, activation='relu'),
    #  tf.keras.layers.Dense(95, activation='relu'),
        tf.keras.layers.Dense(1)])
    return model

# Standard Backpropagation optimization method
def compile_network(model, epochs, X, y, learning_rate=0.001, verbose=0):
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        loss = 'mean_squared_error',
        optimizer = optimizer,
        metrics = ['mse']
    )
    #model.fit(X.values, y.values, epochs = epochs, verbose='none')
    X_norm = normalize_solution(X)
    # randomly shuffle the data
    idx = np.random.permutation(len(X_norm))
    X_norm = X_norm[idx]
    y = y[idx]
    model.fit(X_norm, y, epochs = epochs, verbose=verbose, validation_split=0.2)

# Get error
def get_error(model, X, y):
    X_norm = normalize_solution(X)
    scores = model.evaluate(X_norm,y)
    return scores[1]

# Get Fitness prediction
def get_prediction(model, x):
    x_norm = normalize_solution(x)
    return model.predict(x_norm, verbose=0)[0][0]

def normalize_solution(sol):
    sol = sol.astype(float)
    return (sol - min_interval) / (max_interval - min_interval)

def ANN_training(archive):
    X_train = np.array([s["string"] for s in archive])
    Y_train = np.array([s["fitness"] for s in archive])
    d = len(X_train[0])
    model = get_model(d)
    compile_network(model, 100, X_train, Y_train, learning_rate=1e-4)
    return model

if __name__ == "__main__":
    test_file = "solutions.csv"
    num_train = 8192
    data = np.loadtxt(test_file, delimiter=',', skiprows=1, max_rows=num_train)
    X = data[:, :-1]
    Y = data[:, -1]
    model = get_model()
    compile_network(model, 100, X, Y, learning_rate=1e-4, verbose=1)
    print(get_error(model, X, Y))
    print(get_prediction(model, X[0].reshape(1, -1)))
