from pathlib import Path
from src.train_models import train

if __name__ == "__main__":
    train(Path(__file__).resolve().parent)
