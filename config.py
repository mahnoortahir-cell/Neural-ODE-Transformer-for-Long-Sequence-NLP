class Config:
    hidden_size = 128
    depth = 4
    vocab_size = 32000
    num_classes = 10
    lr = 1e-4
    batch_size = 16
    max_len = 2048
    epochs = 5
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
