import numpy as np
from cvxopt import matrix, solvers
import matplotlib.pyplot as plt
import pandas as pd

solvers.options['show_progress'] = False


class DualSVM:
    
    def __init__(self, tol=1e-5):
        self.tol = tol
        self.alpha = None
        self.w = None
        self.b = None
        self.support_vectors = None
        self.support_vector_labels = None
        self.support_vector_indices = None
        
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        K = np.dot(X, X.T)
        Q = (y[:, None] * y[None, :]) * K
        
        p = -np.ones(n_samples)
        
        G = -np.eye(n_samples)
        h = np.zeros(n_samples)
        
        A = y.reshape(1, -1).astype(float)
        b = np.zeros(1)
        
        P_matrix = matrix(Q)
        q_matrix = matrix(p)
        G_matrix = matrix(G)
        h_matrix = matrix(h)
        A_matrix = matrix(A)
        b_matrix = matrix(b)
        
        solution = solvers.qp(P_matrix, q_matrix, G_matrix, h_matrix, A_matrix, b_matrix)
        
        self.alpha = np.array(solution['x']).flatten()
        
        sv_indices = self.alpha > self.tol
        self.support_vector_indices = np.where(sv_indices)[0]
        self.support_vectors = X[sv_indices]
        self.support_vector_labels = y[sv_indices]
        self.support_alphas = self.alpha[sv_indices]
        
        self.w = np.sum(self.alpha[:, None] * y[:, None] * X, axis=0)
        
        if np.sum(sv_indices) > 0:
            self.b = np.mean(y[sv_indices] - np.dot(X[sv_indices], self.w))
        else:
            self.b = 0.0
        
        print(f"QP求解完成")
        print(f"目标函数值: {solution['primal objective']:.4f}")
        print(f"支撑向量数量: {len(self.support_vector_indices)}/{n_samples}")
        
        return self
    
    def predict(self, X):
        decision = np.dot(X, self.w) + self.b
        return np.sign(decision)
    
    def decision_function(self, X):
        return np.dot(X, self.w) + self.b
    
    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)


def plot_decision_boundary(X, y, model, X_test=None, y_test=None, filename=None):
    plt.figure(figsize=(10, 8))
    
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    
    Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, levels=[-np.inf, 0, np.inf], alpha=0.3, colors=['blue', 'red'])
    plt.contour(xx, yy, Z, levels=[-1, 0, 1], colors=['gray', 'black', 'gray'],
                linestyles=['--', '-', '--'], linewidths=[2, 3, 2])
    
    plt.scatter(X[y == 1, 0], X[y == 1, 1], c='red', marker='o', s=50, label='Train +1', alpha=0.6)
    plt.scatter(X[y == -1, 0], X[y == -1, 1], c='blue', marker='s', s=50, label='Train -1', alpha=0.6)
    
    if X_test is not None and y_test is not None:
        plt.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1], 
                   c='red', marker='^', s=100, label='Test +1', edgecolors='black', linewidths=1.5)
        plt.scatter(X_test[y_test == -1, 0], X_test[y_test == -1, 1], 
                   c='blue', marker='v', s=100, label='Test -1', edgecolors='black', linewidths=1.5)
    
    if model.support_vectors is not None:
        plt.scatter(model.support_vectors[:, 0], model.support_vectors[:, 1],
                   s=200, linewidth=2, facecolors='none', edgecolors='green',
                   label='Support Vectors')
    
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title('Dual SVM (Hard-Margin)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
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
        
        print("\nDual SVM (Hard-Margin)")
        print("-" * 60)
        
        svm = DualSVM()
        svm.fit(X_train, y_train)
        
        print(f"\nw: {svm.w}")
        print(f"b: {svm.b:.4f}")
        print(f"\nSupport vector indices: {svm.support_vector_indices.tolist()}")
        print(f"\nNon-zero alpha:")
        for idx in svm.support_vector_indices[:10]:
            print(f"  alpha[{idx}] = {svm.alpha[idx]:.4f}, y[{idx}] = {int(y_train[idx]):+d}")
        
        train_acc = svm.score(X_train, y_train)
        test_acc = svm.score(X_test, y_test)
        
        print(f"\nTraining accuracy: {train_acc:.4f}")
        print(f"Test accuracy: {test_acc:.4f}")
        
        output_file = f"dual_svm_{dataset_name.replace('.csv', '')}.png"
        plot_decision_boundary(X_train, y_train, svm, X_test, y_test, output_file)

