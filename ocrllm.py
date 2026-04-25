from oobaAPI import AIModel
import sys
import subprocess
import pytesseract
from sklearn import model_selection
import win32gui
from PIL import ImageGrab, Image
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen
from PyQt5.QtCore import QTimer, Qt, QRect, QEvent
import keyboard
import asyncio

from fast_sentence_transformers import FastSentenceTransformer as SentenceTransformer
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
import os
import time
import pickle
import ast
import easyocr
import csv
from openpyxl import Workbook

# Note
# Take screenshot of screen
# Show screenshot fullscreen
# Select from that and crop to selection
# Avoid transparent screen issue
# Seems to be how Normcap works
# Also need to add a way to choose a specific window
# or different screens

os.environ["TRANSFORMERS_CACHE"] = "./cache"
os.environ["HF_HOME"] = "./cache"
os.environ["TORCH_HOME"] = "./cache"


# Check if file exists
def file_exists(path):
    return os.path.isfile(path)


start_time = time.time()
reader = easyocr.Reader(["en"], model_storage_directory="./cache")
# use any sentence-transformer
# model_id = "all-MiniLM-L6-v2"
model_id = "intfloat/e5-large-v2"
model = SentenceTransformer(model_id, device="cpu", quantize=True)

# Read the CSV file into a DataFrame
df = pd.read_csv("tariff.csv", dtype=str)

# Read the cells from a particular column into a list
descriptions = df["Description"].tolist()
tariff_codes = df["Product"].tolist()

if file_exists(f"embeddings_{model_id.replace('/', '_')}.pkl"):
    # Load the embeddings
    with open(f"embeddings_{model_id.replace('/', '_')}.pkl", "rb") as f:
        option_embeddings = pickle.load(f)
else:
    with open(f"embeddings_{model_id.replace('/', '_')}.pkl", "wb") as f:
        option_embeddings = model.encode(descriptions)
        pickle.dump(option_embeddings, f)
print("--- Load took %s seconds ---" % (time.time() - start_time))


def get_closest_names(query: str, options: list, top_k: int = 5):
    """Get the closest matching names from a list of options based on a given query.
    @param query (str): The query string to search for.
    @param options (list): A list of strings to search through.
    @param top_k (int): The maximum number of closest matches to return.
    @return: The closest matching strings from the options list, or an empty list if no match is close enough.
    @rtype: list"""

    query_embedding = model.encode([query])

    # Calculate pairwise cosine similarities
    similarities = 1 - cdist(query_embedding, option_embeddings, metric="cosine")[0]
    closest_match_indices = np.argsort(similarities)[::-1]
    closest_match_similarities = similarities[closest_match_indices]

    # Filter out matches below similarity threshold and remove duplicates
    closest_matches = []
    seen = set()
    for i, similarity in zip(closest_match_indices, closest_match_similarities):
        if similarity >= 0.3 and options[i] not in seen and len(tariff_codes[i]) == 6:
            closest_matches.append(i)
            seen.add(options[i])
            if len(closest_matches) >= top_k:
                break

    # Ensure there are always top_k results
    closest_matches += [-1] * (top_k - len(closest_matches))

    return closest_matches


top_k = 8
generator = AIModel(host="localhost:7860")


def save_txt(prompt):
    title = "Gen title here"
    with open(f"{title}.txt", "w") as f:
        f.write(prompt)
    # Show txt
    subprocess.Popen(["notepad", f"{title}.txt"])


def save_md(prompt):
    title = "Gen title here"
    with open(f"{title}.md", "w") as f:
        f.write(prompt.replace("\n", "\n\n"))


def save_spreadsheet(data):
    data = data.strip().split("\n")
    print(data)
    for i in range(len(data)):
        data[i] = [item.strip() for item in data[i].split(":")]

    # Append headers to start of list
    data.insert(0, ["Description", "Tariff Code"])
    print(data)
    title = "Gen title here"
    # Save CSV
    with open(f"{title}.csv", "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(data)

    # Save XLSX
    workbook = Workbook()
    sheet = workbook.active

    for row in data:
        sheet.append(row)
    try:
        workbook.save(f"{title}.xlsx")
    except PermissionError:
        print("PermissionError: file may be in use.")
        pass


def generate_text(data, ins1, ins2, assistant):
    preprompt = f"""USER: {ins1}
BEGININPUT
BEGINCONTEXT
{data}
ENDCONTEXT
ENDINPUT
BEGININSTRUCTION
{ins2}
ENDINSTRUCTION
ASSISTANT: {assistant}"""
    # Summarise the given information.
    tokens = generator.response_stream(preprompt)
    full_text = ""

    for token in tokens:
        token = token.replace(preprompt, "")
        full_text += token
        yield token


pytesseract.pytesseract.tesseract_cmd = "C:\Program Files\Tesseract-OCR\\tesseract"


def screenGrab(rect):
    """Given a rectangle, return a PIL Image of that part of the screen.
    Handles a Linux installation with and older Pillow by falling-back
    to using XLib"""
    global use_grab
    x, y, width, height = rect

    image = ImageGrab.grab(bbox=[x, y, x + width, y + height])
    return image


def process_img(img):
    img = np.array(img)
    text = reader.readtext(img, min_size=20, detail=0)
    text = ("\n".join(text)).strip()

    if len(text) <= 0:
        print("No text found")
        return

    generated = ""
    for token in generate_text(
        text,
        "Return the descriptions of these products as a list.",
        "Extract the names of the products from the provided text, adding in proper details",
        "Here is the list of products:\n['",
    ):
        generated += token
        if "]" in token:
            break

    result = "['" + generated
    result = ast.literal_eval(result)
    print(result)

    results = ""
    final_results = ""

    for j in result:
        # Local results for input to LLM
        local_results = ""
        local_results += (
            f"For the product with description '{j}', here are possible tariff codes:\n"
        )

        t = get_closest_names("query: " + str(j), descriptions, top_k)
        results += f"{j}\n"
        # Remove any duplicates
        t = sorted(set(t), key=t.index)

        # Record time
        start_time = time.time()
        if t is not []:
            for i in t:
                results += f"- {descriptions[i]} ({str(tariff_codes[i])})\n"
                local_results += (
                    f"Desc: {descriptions[i]}, tariff code: {str(tariff_codes[i])}\n"
                )
                print(f"- {descriptions[i]} ({str(tariff_codes[i])})")
        print("--- %s seconds ---" % (time.time() - start_time))

        gen = ""
        print("Best option: ", end="", flush=True)
        for token in generate_text(
            local_results,
            "",
            "Return best fitting tariff code for the given item.",
            f"This tariff code is the best fitting option to classify the item, {j}: Tariff Code: ",
        ):
            print(token, end="", flush=True)
            gen += token
        final_results += j.strip() + ": " + gen + "\n"
        print("")

    save_txt(
        "Generation: ['"
        + generated
        + f"\nFinal results:\n{final_results}"
        + "\nResults:\n"
        + results
    )
    save_md(
        "## Generation: ['"
        + generated
        + f"\n## Final results:\n{final_results}"
        + "\n## Results:\n"
        + results
    )
    save_spreadsheet(final_results)
    exit()


class WindowCapture(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Window Capture")
        self.setGeometry(100, 100, 400, 300)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setStyleSheet("background-color: black")
        self.setWindowOpacity(0.2)

        self.label = QLabel(self)
        self.label.setGeometry(10, 10, 380, 280)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.capture_window)

        self.selecting = False
        self.selection = QRect()

        keyboard.add_hotkey("ctrl+alt+f", self.toggle_window)

    def mousePressEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self.selecting = True
            self.selection.setTopLeft(event.pos())
            self.selection.setBottomRight(event.pos())
            self.update()

    def mouseMoveEvent(self, event):
        if self.selecting:
            self.selection.setBottomRight(event.pos())
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.selecting:
            self.left = min(self.selection.left(), self.selection.right())
            self.top = min(self.selection.top(), self.selection.bottom())
            self.right = max(self.selection.left(), self.selection.right())
            self.bottom = max(self.selection.top(), self.selection.bottom())
            QTimer.singleShot(0, self.run_img_process)
            self.selecting = False
            self.update()

    def run_img_process(self):
        async def async_func():
            img = self.capture_window()
            self.clear_selection()
            self.hide()
            process_img(img)
            print("\n")

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(async_func())
        loop.close()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(self.selection)

    def capture_window(self):
        hwnd = win32gui.GetForegroundWindow()
        rect = win32gui.GetWindowRect(hwnd)

        if self.selecting:
            painter = QPainter()
            painter.begin(self)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(self.selection)
            painter.end()

        if self.selection.isNull():
            img = ImageGrab.grab(rect)  # Capture the entire window
        else:
            capture_rect = (self.left, self.top, self.right, self.bottom)
            img = ImageGrab.grab(capture_rect)

        return img

    def toggle_window(self):
        if self.isHidden():
            self.show()
            self.setFocus()
        else:
            self.hide()

    def clear_selection(self):
        self.selection = QRect()
        self.update()


if __name__ == "__main__":
    app = QApplication([])
    window = WindowCapture()
    window.showFullScreen()
    app.exec_()
