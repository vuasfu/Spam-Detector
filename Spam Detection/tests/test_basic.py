"""Запуск из корня проекта: py -3.11 -m unittest discover -s tests -v"""

import unittest
from numbers import Real
from urllib.request import urlopen

from app import app, predict_spam


class TestSpamDetection(unittest.TestCase):
    def test_prediction(self):
        """1. Модель обрабатывает короткое сообщение без ошибок."""
        result = predict_spam("Are we still meeting at six?")
        self.assertTrue(result)

    def test_prediction_format(self):
        """2. Ответ содержит две вероятности, которые в сумме дают единицу."""
        result = predict_spam("Congratulations! You won a free prize. Call now!")

        self.assertIsInstance(result, dict)
        self.assertEqual(set(result), {"Обычное сообщение", "Спам"})

        for probability in result.values():
            self.assertIsInstance(probability, Real)
            self.assertGreaterEqual(probability, 0)
            self.assertLessEqual(probability, 1)

        self.assertAlmostEqual(sum(result.values()), 1.0, places=6)

    def test_web_app(self):
        """3. Запускаем Gradio, запрашиваем главную страницу и выключаем сервер."""
        try:
            _, local_url, _ = app.launch(
                server_name="127.0.0.1",
                share=False,
                prevent_thread_lock=True,
                quiet=True,
            )
            with urlopen(local_url, timeout=10) as response:
                self.assertEqual(response.status, 200)
                self.assertIn(b"gradio-app", response.read())
        finally:
            app.close()


if __name__ == "__main__":
    unittest.main()
