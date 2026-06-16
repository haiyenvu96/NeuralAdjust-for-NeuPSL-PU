from collections import defaultdict

class OutputLoader:
    def __init__(self, inferred_file_path):
        self.file_path = inferred_file_path
        self.sample_probs = defaultdict(dict)
        self.predicted_labels = {}

    def load_file(self):
        with open(self.file_path, "r") as file:

            for line in file:
                parts = line.strip().split()
                if len(parts) != 3:
                    continue

                idx, label, prob = parts
                idx = int(idx)
                label = int(label)
                prob = float(prob)

                self.sample_probs[idx][label] = prob
        
        for idx, probs in self.sample_probs.items():
            self.predicted_labels[idx] = max(probs, key=probs.get)

    def get_predictions(self):
        return self.predicted_labels

    def get_probability(self):
        return self.sample_probs
    
# ======================================================================================================================
