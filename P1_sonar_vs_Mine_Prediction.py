import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "sonar_data.csv"

if not DATA_PATH.exists():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/sonar/sonar.all-data"
    pd.read_csv(url, header=None).to_csv(DATA_PATH, header=False, index=False)
    print(f"Downloaded dataset to {DATA_PATH}")
else:
    print(f"Using existing dataset at {DATA_PATH}")

sonar_data = pd.read_csv(DATA_PATH, header=None)

print("Dataset shape:", sonar_data.shape)
print("Label counts:\n", sonar_data[60].value_counts())

X = sonar_data.drop(columns=60)
Y = sonar_data[60]

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.1, stratify=Y, random_state=1
)

print("Training shape:", X_train.shape)
print("Test shape:", X_test.shape)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)

train_accuracy = accuracy_score(model.predict(X_train), Y_train)
test_accuracy = accuracy_score(model.predict(X_test), Y_test)

print('Accuracy on training data :', train_accuracy)
print('Accuracy on test data :', test_accuracy)

input_data = (
    0.0047,0.0059,0.0080,0.0554,0.0883,0.1278,0.1674,0.1373,0.2922,0.3469,
    0.3265,0.3263,0.2301,0.1253,0.2102,0.2401,0.1928,0.1673,0.1228,0.0902,
    0.1557,0.3291,0.5268,0.6740,0.7906,0.8938,0.9395,0.9493,0.9040,0.9151,
    0.8828,0.8086,0.7180,0.6720,0.6447,0.6879,0.6241,0.4936,0.4144,0.4240,
    0.4546,0.4392,0.4323,0.4921,0.4710,0.3196,0.2241,0.1806,0.0990,0.0251,
    0.0129,0.0095,0.0126,0.0069,0.0039,0.0068,0.0060,0.0045,0.0002,0.0029
)
input_array = np.asarray(input_data).reshape(1, -1)
prediction = model.predict(input_array)[0]
print('Prediction for sample input:', prediction)

if prediction == 'R':
    print('The object is a Rock')
else:
    print('The object is a Mine')
