from flask import Flask, render_template, send_file
import sqlite3, pandas as pd
from io import BytesIO

app = Flask(__name__)
DB = "attendance.db"

def get_rows():
    conn = sqlite3.connect(DB)
    df = pd.read_sql_query("SELECT * FROM attendance ORDER BY datetime DESC", conn)
    conn.close()
    return df

@app.route("/")
def index():
    df = get_rows()
    return render_template("index.html", records=df.to_dict(orient="records"))

@app.route("/export")
def export():
    df = get_rows()
    buffer = BytesIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="attendance.csv")

if __name__ == "__main__":
    app.run(debug=True)
