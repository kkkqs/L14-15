import numpy as np
from cvxopt import matrix, solvers
import matplotlib.pyplot as plt
import pandas as pd

solvers.options['show_progress'] = False


class PrimalSVM:
    
    def __init__(self):
        self.w = None
        self.b = None
        
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        P = np.zeros((n_features + 1, n_features + 1))
        P[:n_features, :n_features] = np.eye(n_features)
        
        q = np.zeros(n_features + 1)
        
        G = np.zeros((n_samples, n_features + 1))
        for i in range(n_samples):
            G[i, :n_features] = -y[i] * X[i]
            G[i, n_features] = -y[i]
        
        h = -np.ones(n_samples)
        
        P = matrix(P)
        q = matrix(q)
        G = matrix(G)
        h = matrix(h)
        
        solution = solvers.qp(P, q, G, h)
        
        params = np.array(solution['x']).flatten()
        self.w = params[:n_features]
        self.b = params[n_features]
        
        print(f"QP求解完成")
        print(f"目标函数值: {solution['primal objective']:.4f}")
        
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
    
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title('Primal SVM (Hard-Margin)')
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
        
        print("\nPrimal SVM (QP Solver)")
        print("-" * 60)
        
        svm = PrimalSVM()
        svm.fit(X_train, y_train)
        
        print(f"\nw: {svm.w}")
        print(f"b: {svm.b:.4f}")
        print(f"||w||: {np.linalg.norm(svm.w):.4f}")
        print(f"Margin: {2.0 / np.linalg.norm(svm.w):.4f}")
        
        train_acc = svm.score(X_train, y_train)
        test_acc = svm.score(X_test, y_test)
        
        print(f"\nTraining accuracy: {train_acc:.4f}")
        print(f"Test accuracy: {test_acc:.4f}")
        
        output_file = f"primal_svm_{dataset_name.replace('.csv', '')}.png"
        plot_decision_boundary(X_train, y_train, svm, X_test, y_test, output_file)
