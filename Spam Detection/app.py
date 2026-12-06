import gradio as gr
import joblib

model = joblib.load("models/spam_model.joblib")

def predict_spam(text):
    if not text or not text.strip():
        raise gr.Error("Введите текст сообщения.")
    probabilities = model.predict_proba([text])
    return {
        "Обычное сообщение": probabilities[0][0],
        "Спам": probabilities[0][1]
    }

with gr.Blocks() as app:
    gr.Markdown("# Spam Detection")
    gr.Markdown("## Определение спама в текстовых сообщениях с помощью ML")
    with gr.Row():
        with gr.Column():
            message = gr.Textbox(
                label="Текст сообщения",
                placeholder="Введите сообщение: ",
                lines=6,
                interactive=True
            )
            check_button = gr.Button("Проверить сообщение")
            clear_button = gr.Button("Очистить")
        with gr.Column():
            result = gr.Label(label="Результат проверки")
        check_button.click(fn=predict_spam, inputs=message, outputs=result)
        clear_button.click(fn=lambda: ("", None), outputs=[message, result])

if __name__ == "__main__":
    app.launch()
