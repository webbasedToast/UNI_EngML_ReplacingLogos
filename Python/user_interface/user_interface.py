import tkinter as tk

from tkinter import filedialog
from PIL import Image, ImageTk
from PIL.Image import Image

global image_input


class LogoFraud:
    def __init__(self, root):
        self.root = root
        self.img = None

        self.root.title("Logo Fraud UI")
        self.root.geometry("1600x900")

        self.import_button = tk.Button(root, text='Import Image', command=self.import_file)
        self.action_button = tk.Button(root, text='Mark Logo', command=self.mark_logo)
        self.img_label = tk.Label(root)

        self.import_button.grid(row=0, column=0, sticky=tk.NW, padx=10, pady=10)
        self.action_button.grid(row=0, column=1, sticky=tk.NE, padx=10, pady=10)
        self.img_label.grid(row=1, column=2, columnspan=2, sticky=tk.NW)

        self.root.mainloop()

    def display_img(self, image):
        self.img = image.resize((1280, 720))

        tk_img = ImageTk.PhotoImage(self.img)

        self.img_label.configure(image=tk_img)
        self.img_label.image = tk_img

    def import_file(self):
        file_path = filedialog.askopenfilename(title='Select file to import',
                                               filetypes=[("Image files", "*.png;*.jpg;*.jpeg")])
        if file_path:
            print(f"Selected file: {file_path}")
            image_input = Image.open(file_path)
            self.display_img(image_input)

    def mark_logo(self):
        """
        TODO: use image_input for the ML Stuff
        Takes the image gotten from import file and passes it into the logo detection (usage.ipynb).
        Gets the image with the marked logo from the detection and displays it in the UI.
        """
        cvIMG_placeholder = None  # Replace with image_np from usage.ipynb
        self.display_img(Image.fromarray(cvIMG_placeholder))


if __name__ == "__main__":
    app = LogoFraud(tk.Tk())
