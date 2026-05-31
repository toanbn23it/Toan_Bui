from src.models.train import train_model


if __name__ == "__main__":
    metrics = train_model()
    print(f"Training completed. Accuracy: {metrics['accuracy']:.4f}")
