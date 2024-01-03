import customtkinter as ctk

from customtkinter import filedialog
from PIL import Image

global image_input
ctk.set_appearance_mode('light')


class ReBrand:
    def __init__(self, root):
        self.root = root
        self.img = None

        self.root.title("ReBrand")
        self.root.geometry("1600x900")

        self.import_button = ctk.CTkButton(master=root, text='Import Image', command=self.import_file)
        self.action_button = ctk.CTkButton(master=root, text='Mark Logo', command=self.mark_logo)
        self.img_label = ctk.CTkLabel(master=root, text='')

        self.import_button.grid(row=0, column=0, sticky=ctk.NW, padx=10, pady=10)
        self.action_button.grid(row=1, column=0, sticky=ctk.NW, padx=10, pady=10)
        self.img_label.grid(row=2, column=1, sticky=ctk.NW, padx=(20, 20), pady=(15, 20))

        # Build Waiting Dialogs
        # self.waiting_dialog = tk.Toplevel(self.root)
        # self.waiting_dialog.title("Waiting..")
        # self.waiting_dialog.geometry("250x50")
        # self.waiting_dialog.lift()
        # self.waiting_dialog.withdraw()
        # self.waiting_dialog_label = ttk.Label(self.waiting_dialog, text="Please wait while the image is being processed")

        self.root.mainloop()

    def display_img(self, image):
        """ Displays the image in the UI. """
        ctk_img = ctk.CTkImage(image, size=(1280, 720))

        self.img_label.configure(image=ctk_img)
        self.img_label.image = ctk_img

    def import_file(self):
        """ Opens a file dialog to import an image. """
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
        # self.waiting_dialog.deiconify()

        cvIMG_placeholder = None  # Replace with image_np from usage.ipynb
        self.display_img(Image.fromarray(cvIMG_placeholder))

        # self.waiting_dialog.withdraw()


if __name__ == "__main__":
    app = ReBrand(ctk.CTk())
