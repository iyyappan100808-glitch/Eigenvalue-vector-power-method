from flask import Flask, render_template, request, jsonify
import numpy as np

app = Flask(__name__)

# ---------------------------
# POWER METHOD FUNCTION
# ---------------------------
def power_method(A, max_iter=100, tol=1e-8):
    n = A.shape[0]

    # Initial guess vector
    x = np.ones(n)
    x = x / np.linalg.norm(x)

    for _ in range(max_iter):
        y = np.dot(A, x)

        # Prevent division by zero
        if np.linalg.norm(y) == 0:
            raise ValueError("Zero vector encountered.")

        x_new = y / np.linalg.norm(y)

        # Convergence check
        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            break

        x = x_new

    # Rayleigh Quotient (Accurate eigenvalue)
    lambda_final = np.dot(x.T, np.dot(A, x))

    return float(lambda_final), x


# ---------------------------
# ROUTES
# ---------------------------
@app.route('/')
def home():
    return render_template("index.html")


@app.route('/power', methods=['POST'])
def calculate():
    data = request.json
    matrix_str = data['matrix']

    # Convert input string to NumPy matrix
    matrix = np.array([
        [float(num) for num in row.split()]
        for row in matrix_str.strip().split('\n')
    ])

    # Check if matrix is square
    if matrix.shape[0] != matrix.shape[1]:
        return jsonify({"error": "Matrix must be square"}), 400

    eigenvalue, eigenvector = power_method(matrix)

    # Return 1 decimal value
    return jsonify({
        "eigenvalue": round(eigenvalue, 1),
        "eigenvector": np.round(eigenvector, 1).tolist()
    })


# ---------------------------
# MAIN
# ---------------------------
if __name__ == '__main__':
    app.run(debug=True)