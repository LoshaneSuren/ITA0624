# Simple Candidate Elimination Algorithm

def candidate_elimination(data):
    n = len(data[0]) - 1
    S = ['0'] * n
    G = ['?'] * n

    for row in data:
        if row[-1] == 'Yes':   # Positive example
            for i in range(n):
                if S[i] == '0':
                    S[i] = row[i]
                elif S[i] != row[i]:
                    S[i] = '?'

    return S, G


training_data = [
    ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Rainy', 'Cold', 'High', 'Weak', 'Cool', 'Change', 'No'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Cool', 'Change', 'Yes']
]

S, G = candidate_elimination(training_data)

print("Specific Hypothesis:", S)
print("General Hypothesis:", G)
