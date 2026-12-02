"""CoffeeMLP ONNX classifier."""
import numpy as np

class CoffeeMLPONNX:
    def __init__(self, session, classes):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name
        self.classes = list(classes)
        if len(self.classes) != 7:
            raise ValueError("CoffeeMLP requires exactly seven classes.")

    def predict_proba(self, features):
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != 768:
            raise ValueError(f"Expected feature matrix (N,768), got {features.shape}")
        if len(features) == 0:
            return np.empty((0, 7), dtype=np.float32)
        logits = self.session.run([self.output_name], {self.input_name: features})[0]
        logits = np.asarray(logits, dtype=np.float32)
        logits -= np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / np.sum(exp, axis=1, keepdims=True)

    def predict(self, features):
        probs = self.predict_proba(features)
        return np.argmax(probs, axis=1), probs
