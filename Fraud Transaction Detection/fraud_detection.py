import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


def load_transaction_data(data_dir: str) -> pd.DataFrame:
    dataframes = []

    for filename in sorted(os.listdir(data_dir)):
        if filename.endswith(".pkl"):
            file_path = os.path.join(data_dir, filename)
            df = pd.read_pickle(file_path)
            dataframes.append(df)

    if not dataframes:
        raise ValueError("No PKL files found in the data directory")

    return pd.concat(dataframes, ignore_index=True)


def visualize_fraud_distribution(data: pd.DataFrame) -> None:
    fraud_counts = data["TX_FRAUD"].value_counts()

    fraud_counts.plot(kind="bar")
    plt.title("Fraud vs Non-Fraud Transactions")
    plt.xlabel("Transaction Type (0 = Legit, 1 = Fraud)")
    plt.ylabel("Number of Transactions")
    plt.tight_layout()
    plt.savefig("output.png")
    plt.show()


def train_fraud_model(data: pd.DataFrame) -> None:
    features = data[["TX_AMOUNT", "CUSTOMER_ID", "TERMINAL_ID"]]
    target = data["TX_FRAUD"]

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    print(f"Model Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:")
    print(matrix)


def main():
    data_directory = "data"

    transactions = load_transaction_data(data_directory)
    print(f"Dataset loaded successfully. Shape: {transactions.shape}")

    visualize_fraud_distribution(transactions)
    train_fraud_model(transactions)

    print("Fraud detection pipeline executed successfully.")


if __name__ == "__main__":
    main()
