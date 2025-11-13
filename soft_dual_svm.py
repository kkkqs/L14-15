import numpy as np
from cvxopt import matrix, solvers
import matplotlib.pyplot as plt
import pandas as pd

solvers.options['show_progress'] = False


class SoftDualSVM:
    
    def __init__(self, C=1.0, gamma=0.5, tol=1e-5):
        self.C = C
        self.gamma = gamma
        self.tol = tol
        self.alpha = None
        self.b = None
        self.X_train = None
        self.y_train = None
        self.support_vectors = None
        self.support_vector_labels = None
        self.support_vector_alphas = None
    
    def _kernel_function(self, X1, X2):
        X1_norm = np.sum(X1 ** 2, axis=1).reshape(-1, 1)
        X2_norm = np.sum(X2 ** 2, axis=1).reshape(1, -1)
        distances = X1_norm + X2_norm - 2 * np.dot(X1, X2.T)
        return np.exp(-self.gamma * distances)
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.X_train = X
        self.y_train = y
        
        K = self._kernel_function(X, X)
        
        P = np.outer(y, y) * K
        q = -np.ones(n_samples)
        
        G = np.vstack([-np.eye(n_samples), np.eye(n_samples)])
        h = np.hstack([np.zeros(n_samples), self.C * np.ones(n_samples)])
        
        A = y.reshape(1, -1).astype(float)
        b_eq = np.zeros(1)
        
        P = matrix(P)
        q = matrix(q)
        G = matrix(G)
        h = matrix(h)
        A = matrix(A)
        b_eq = matrix(b_eq)
        
        sol = solvers.qp(P, q, G, h, A, b_eq)
        self.alpha = np.array(sol['x']).flatten()
        
        sv_idx = self.alpha > self.tol
        self.support_vectors = X[sv_idx]
        self.support_vector_labels = y[sv_idx]
        self.support_vector_alphas = self.alpha[sv_idx]
        
        b_values = []
        for i in np.where(sv_idx)[0]:
            b_i = y[i] - np.sum(self.alpha * y * K[:, i])
            b_values.append(b_i)
        self.b = np.mean(b_values)
        
        return self
    
    def decision_function(self, X):
        K = self._kernel_function(self.X_train, X)
        return np.sum(self.alpha * self.y_train * K.T, axis=1) + self.b
    
    def predict(self, X):
        return np.sign(self.decision_function(X))
    
    def score(self, X, y):
        return np.mean(self.predict(X) == y)


def plot_decision_boundary(svm, X, y, X_test=None, y_test=None, filename=None):
    plt.figure(figsize=(10, 8))
    
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    
    Z = svm.decision_function(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, levels=[-np.inf, 0, np.inf], alpha=0.3, colors=['blue', 'red'])
    plt.contour(xx, yy, Z, levels=[0], colors='black', linewidths=2)
    plt.contour(xx, yy, Z, levels=[-1, 1], colors='black', linewidths=1, linestyles='--')
    
    plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], c='red', marker='o', s=50, label='Train +1', alpha=0.6)
    plt.scatter(X[y == -1][:, 0], X[y == -1][:, 1], c='blue', marker='s', s=50, label='Train -1', alpha=0.6)
    
    if X_test is not None and y_test is not None:
        plt.scatter(X_test[y_test == 1][:, 0], X_test[y_test == 1][:, 1], 
                   c='red', marker='^', s=100, label='Test +1', edgecolors='black', linewidths=1.5)
        plt.scatter(X_test[y_test == -1][:, 0], X_test[y_test == -1][:, 1], 
                   c='blue', marker='v', s=100, label='Test -1', edgecolors='black', linewidths=1.5)
    
    if svm.support_vectors is not None:
        plt.scatter(svm.support_vectors[:, 0], svm.support_vectors[:, 1],
                   s=200, facecolors='none', edgecolors='green', linewidths=2, label='Support Vectors')
    
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title(f'Soft-Margin Dual SVM (RBF, C={svm.C}, gamma={svm.gamma})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    for dataset_name in ['dataset.csv', 'dataset2.csv']:
        print("\n" + "=" * 60)
        print(f"Processing {dataset_name}")
        print("=" * 60)
        
        df = pd.read_csv(dataset_name)
        
        train_df = df[df['split'] == 'train']
        test_df = df[df['split'] == 'test']
        
        X_train = train_df[['x1', 'x2']].values
        y_train = train_df['y'].values
        X_test = test_df[['x1', 'x2']].values
        y_test = test_df['y'].values
        
        print("\nSoft-Margin Dual SVM (RBF kernel)")
        print("-" * 60)
        
        C = 1.0
        gamma = 0.5
        
        svm = SoftDualSVM(C=C, gamma=gamma)
        svm.fit(X_train, y_train)
        
        train_acc = svm.score(X_train, y_train)
        test_acc = svm.score(X_test, y_test)
        
        sv_indices = np.where(svm.alpha > svm.tol)[0]
        
        print(f"\nC = {C}, gamma = {gamma}")
        print(f"Support vectors: {len(svm.support_vectors)}")
        print(f"Support vector indices: {sv_indices.tolist()}")
        print(f"Training accuracy: {train_acc:.4f}")
        print(f"Test accuracy: {test_acc:.4f}")
        
        output_file = f"soft_dual_svm_{dataset_name.replace('.csv', '')}.png"
        plot_decision_boundary(svm, X_train, y_train, X_test, y_test, output_file)
