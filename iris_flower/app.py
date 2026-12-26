from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("iris_model.pkl")

iris_names = ["Setosa", "Versicolor", "Virginica"]

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        sepal_length = float(request.form["sepal_length"])
        sepal_width = float(request.form["sepal_width"])
        petal_length = float(request.form["petal_length"])
        petal_width = float(request.form["petal_width"])

        input_data = [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]]

        result = model.predict(input_data)

        prediction = iris_names[result[0]]

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)