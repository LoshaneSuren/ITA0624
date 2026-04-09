# Simple ID3 (only root selection)

from math import log2

def entropy(data):
    labels = [row[-1] for row in data]
    probs = [labels.count(c)/len(labels) for c in set(labels)]
    return -sum(p * log2(p) for p in probs)

def information_gain(data, col):
    total_entropy = entropy(data)
    values = set(row[col] for row in data)
    weighted = 0
    for v in values:
        subset = [row for row in data if row[col] == v]
        weighted += (len(subset)/len(data)) * entropy(subset)
    return total_entropy - weighted

dataset = [
    ['Sunny', 'Hot', 'High', 'Weak', 'No'],
    ['Sunny', 'Hot', 'High', 'Strong', 'No'],
    ['Overcast', 'Hot', 'High', 'Weak', 'Yes'],
    ['Rain', 'Mild', 'High', 'Weak', 'Yes']
]

gains = [information_gain(dataset, i) for i in range(len(dataset[0]) - 1)]
best_attr = gains.index(max(gains))

print("Best Attribute Index:", best_attr)
