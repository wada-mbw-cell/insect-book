import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
from torchvision.models import resnet50, ResNet50_Weights
import threading
import random

# =========================
# AIモデル
# =========================

model = None
weights = None

def load_model():
    global model, weights

    try:
        weights = ResNet50_Weights.DEFAULT
        model = resnet50(weights=weights)
        model.eval()

        root.after(
            0,
            lambda: status_label.config(
                text="AIの準備ができました！"
            )
        )

    except Exception as e:
        root.after(
            0,
            lambda: status_label.config(
                text="AIの読み込みに失敗しました"
            )
        )
        print(e)


# =========================
# 画面の切り替え
# =========================

def show_home():
    camera_frame.pack_forget()
    home_frame.pack(fill="both", expand=True)


def show_camera():
    home_frame.pack_forget()
    camera_frame.pack(fill="both", expand=True)


def show_collection():
    messagebox.showinfo(
        "わたしのむし図鑑",
        "ここには、これから見つけた昆虫を保存できるようにします！"
    )


# =========================
# 写真を選択
# =========================

def select_image():

    global selected_image

    file_path = filedialog.askopenfilename(
        filetypes=[
            ("画像ファイル", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if not file_path:
        return

    try:
        selected_image = Image.open(file_path).convert("RGB")

        preview = selected_image.copy()
        preview.thumbnail((350, 260))

        photo = ImageTk.PhotoImage(preview)

        image_label.config(image=photo, text="")
        image_label.image = photo

        result_label.config(
            text="写真を読み込みました！\nAIで調べてみましょう。"
        )

    except Exception as e:
        messagebox.showerror("エラー", str(e))


# =========================
# AIで画像を分析
# =========================

def recognize_image():

    if selected_image is None:
        messagebox.showwarning(
            "お知らせ",
            "先に昆虫の写真を選んでください！"
        )
        return

    if model is None:
        messagebox.showinfo(
            "お知らせ",
            "AIモデルを読み込んでいます。少し待ってください。"
        )
        return

    result_label.config(text="AIが写真を調べています...")
    analyze_button.config(state="disabled")

    threading.Thread(
        target=analyze,
        args=(selected_image.copy(),),
        daemon=True
    ).start()


def analyze(image):

    try:
        transform = weights.transforms()
        input_image = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(input_image)

        probabilities = torch.nn.functional.softmax(
            output[0], dim=0
        )

        top5 = torch.topk(probabilities, 5)

        categories = weights.meta["categories"]

        result_text = "【AIの分析結果】\n\n"

        for index, score in zip(top5.indices, top5.values):

            name = categories[index.item()]
            percent = score.item() * 100

            result_text += f"・{name}　{percent:.1f}%\n"

        root.after(
            0,
            lambda: result_label.config(text=result_text)
        )

    except Exception as e:
        root.after(
            0,
            lambda: messagebox.showerror("エラー", str(e))
        )

    finally:
        root.after(
            0,
            lambda: analyze_button.config(state="normal")
        )


# =========================
# メインウィンドウ
# =========================

root = tk.Tk()
root.title("ちいさな森の むし図鑑")
root.geometry("900x650")
root.resizable(False, False)

selected_image = None



# =========================
# 写真・AI分析ページ
# =========================

camera_frame = tk.Frame(
    root,
    bg="#FFF9EC"
)

tk.Label(
    camera_frame,
    text="森で出会った むしたち",
    font=("Meiryo", 25, "bold"),
    bg="#FFF9EC",
    fg="#496B50"
).pack(pady=20)

tk.Label(
    camera_frame,
    text="見つけた昆虫の写真を選んでみよう！",
    font=("Meiryo", 12),
    bg="#FFF9EC",
    fg="#75634E"
).pack(pady=5)

tk.Button(
    camera_frame,
    text="📷  写真を選ぶ",
    font=("Meiryo", 13, "bold"),
    bg="#718F70",
    fg="white",
    relief="flat",
    command=select_image,
    padx=20,
    pady=10
).pack(pady=15)

image_label = tk.Label(
    camera_frame,
    bg="#F4E6C9",
    width=350,
    height=260
)
image_label.pack(pady=10)

analyze_button = tk.Button(
    camera_frame,
    text="🔍  調べる",
    font=("Meiryo", 13, "bold"),
    bg="#D9B98C",
    fg="#594832",
    relief="flat",
    command=recognize_image,
    padx=20,
    pady=10
)
analyze_button.pack(pady=10)

result_label = tk.Label(
    camera_frame,
    text="ここにAIの分析結果が表示されます",
    font=("Meiryo", 11),
    bg="#FFF9EC",
    fg="#75634E",
    justify="left"
)
result_label.pack(pady=10)

status_label = tk.Label(
    camera_frame,
    text="AIモデルを準備しています...",
    font=("Meiryo", 10),
    bg="#FFF9EC",
    fg="#718F70"
)
status_label.pack(pady=5)

tk.Button(
    camera_frame,
    text="← 表紙にもどる",
    font=("Meiryo", 10),
    bg="#F4E6C9",
    fg="#705C46",
    relief="flat",
    command=show_home
).pack(pady=10)


# =========================
# AIモデルの読み込み開始
# =========================

threading.Thread(
    target=load_model,
    daemon=True
).start()

root.mainloop()