import tkinter as tk

from tkinter import filedialog
from PIL import Image, ImageTk


def import_file():
    file_path = filedialog.askopenfilename(title='Select file to import',
                                           filetypes=[("Image files", "*.png;*.jpg;*.jpeg")])

    if file_path:
        print(f"Selected file: {file_path}")

        img = Image.open(file_path)
        img = img.resize((300, 200))

        tk_img = ImageTk.PhotoImage(img)

        image_label.config(image=tk_img)
        image_label.image = tk_img


if __name__ == "__main__":
    app = tk.Tk()
    app.title("Logo Fraud UI")

    import_button = tk.Button(app, text='Import Image', command=import_file)
    import_button.pack(pady=20)

    image_label = tk.Label(app)
    image_label.pack()

    app.mainloop()
