import numpy as np
from cvxopt import matrix, solvers
import matplotlib.pyplot as plt
import pandas as pd

solvers.options['show_progress'] = False


class KernelSVM:
    
    def __init__(self, degree=4, coef0=1.0, tol=1e-5):
        self.degree = degree
        self.coef0 = coef0
        self.tol = tol
        
        self.alpha = None
        self.b = None
        self.X_train = None
        self.y_train = None
        self.support_vectors = None
        self.support_vector_labels = None
        self.support_vector_indices = None
        
    def _kernel_function(self, X1, X2):
        return (np.dot(X1, X2.T) + self.coef0) ** self.degree
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.X_train = X
        self.y_train = y
        
        K = self._kernel_function(X, X)
        
        Q = (y[:, None] * y[None, :]) * K
        p = -np.ones(n_samples)
        
        G = -np.eye(n_samples)
        h = np.zeros(n_samples)
        
        A = y.reshape(1, -1).astype(float)
        b_eq = np.zeros(1)
        
        P_matrix = matrix(Q)
        q_matrix = matrix(p)
        G_matrix = matrix(G)
        h_matrix = matrix(h)
        A_matrix = matrix(A)
        b_matrix = matrix(b_eq)
        
        solution = solvers.qp(P_matrix, q_matrix, G_matrix, h_matrix, A_matrix, b_matrix)
        
        self.alpha = np.array(solution['x']).flatten()
        
        sv_indices = self.alpha > self.tol
        self.support_vector_indices = np.where(sv_indices)[0]
        self.support_vectors = X[sv_indices]
        self.support_vector_labels = y[sv_indices]
        self.support_alphas = self.alpha[sv_indices]
        
        b_values = []
        for i in self.support_vector_indices:
            b_i = y[i] - np.sum(self.alpha * y * K[i, :])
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
    plt.title(f'Hard-Margin Kernel SVM (Polynomial degree={svm.degree}, coef0={svm.coef0})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    datasets = ['dataset.csv']
    
    for dataset_name in datasets:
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
        
        print("\nHard-Margin Kernel SVM (Polynomial degree=4)")
        print("-" * 60)
        
        svm = KernelSVM(degree=4, coef0=1.0)
        svm.fit(X_train, y_train)
        
        train_acc = svm.score(X_train, y_train)
        test_acc = svm.score(X_test, y_test)
        
        print(f"\ncoef0 = {svm.coef0}")
        print(f"Support vectors: {len(svm.support_vectors)}")
        print(f"Support vector indices: {svm.support_vector_indices.tolist()}")
        print(f"Training accuracy: {train_acc:.4f}")
        print(f"Test accuracy: {test_acc:.4f}")
        
        output_file = f"kernel_svm_{dataset_name.replace('.csv', '')}.png"
        plot_decision_boundary(svm, X_train, y_train, X_test, y_test, output_file)
    
