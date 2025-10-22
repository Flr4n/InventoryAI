from flask import Flask, request, jsonify, render_template
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = Flask(__name__)

messages = [
    {"role": "system", "content": "Answer like a normal man in a format that is easy to read"}
]

@app.route("/")
def index():
    return render_template("index.html") 

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_input = data.get("user_input", "")

    if user_input.lower() == "exit":
        messages.clear()
        messages.append({"role": "system", "content": "Answer like a normal man in a format that is easy to read"})
        return jsonify({"reply": "Kilépés. A beszélgetés törölve."})

    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model="gpt-5",
        messages=messages
    )

    assistant_reply = response.choices[0].message.content

    messages.append({"role": "assistant", "content": assistant_reply})

    return jsonify({"reply": assistant_reply})

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
