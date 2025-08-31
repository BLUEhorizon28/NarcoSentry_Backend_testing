from flask import Flask, render_template, request
from model import DrugDetector

app = Flask(__name__)
detector = DrugDetector()

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        text = request.form["text"]
        result = detector.predict(text)
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
