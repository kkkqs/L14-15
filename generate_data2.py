# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pandas as pd

np.random.seed(42)

m1 = np.array([3, 0])
m2 = np.array([0, 3])
cov = np.eye(2)

X1 = np.random.multivariate_normal(m1, cov, 200)
y1 = np.ones(200)

X2 = np.random.multivariate_normal(m2, cov, 200)
y2 = -np.ones(200)

X = np.vstack([X1, X2])
y = np.hstack([y1, y2])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")
print(f"Training +1 class: {np.sum(y_train == 1)}")
print(f"Training -1 class: {np.sum(y_train == -1)}")

plt.figure(figsize=(10, 8))
plt.scatter(X_train[y_train == 1][:, 0], X_train[y_train == 1][:, 1], 
            c='red', marker='o', label='Train +1', alpha=0.6)
plt.scatter(X_train[y_train == -1][:, 0], X_train[y_train == -1][:, 1], 
            c='blue', marker='s', label='Train -1', alpha=0.6)
plt.scatter(X_test[y_test == 1][:, 0], X_test[y_test == 1][:, 1], 
            c='red', marker='^', s=100, label='Test +1', edgecolors='black')
plt.scatter(X_test[y_test == -1][:, 0], X_test[y_test == -1][:, 1], 
            c='blue', marker='v', s=100, label='Test -1', edgecolors='black')
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Dataset2 Distribution (m1=[3,0], m2=[0,3], Cov=I)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('dataset2_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

train_df = pd.DataFrame(X_train, columns=['x1', 'x2'])
train_df['y'] = y_train
train_df['split'] = 'train'

test_df = pd.DataFrame(X_test, columns=['x1', 'x2'])
test_df['y'] = y_test
test_df['split'] = 'test'

df = pd.concat([train_df, test_df], ignore_index=True)
df.to_csv('dataset2.csv', index=False)
print("\nData saved to dataset2.csv")
