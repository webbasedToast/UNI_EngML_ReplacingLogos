import customtkinter as ctk

from customtkinter import filedialog
from PIL import Image

ctk.set_appearance_mode('system')


class ReBrand(ctk.CTk):
    # TODO: Add Waiting Dialogs to Mark and replace Methods
    def __init__(self):
        super().__init__()

        # Configure UI Window
        self.title("ReBrand")
        self.geometry("1600x900")
        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure(2, weight=0)
        self.grid_rowconfigure((0, 1, 2, 3), weight=1)

        # Define Navigation Bar
        self.navbar = ctk.CTkFrame(self, corner_radius=0)
        self.navbar.grid(row=0, column=0, rowspan=4, sticky=ctk.NSEW)
        self.navbar.grid_rowconfigure(3, weight=1)

        # Add Content to Navigation Bar
        self.navbar_label = ctk.CTkLabel(master=self.navbar, text='Change the Logos\ninside an Image',
                                         font=('Arial', 20, 'bold'))
        self.navbar_label.grid(row=0, column=0, sticky=ctk.NSEW, padx=10, pady=(20, 10))
        self.btn_import = ctk.CTkButton(master=self.navbar, text='Import Image', command=self.import_file)
        self.btn_import.grid(row=1, column=0, sticky=ctk.NW, padx=10, pady=10)
        self.btn_mark = ctk.CTkButton(master=self.navbar, text='Mark Logo', command=self.mark_logo)
        self.btn_mark.grid(row=2, column=0, sticky=ctk.NW, padx=10, pady=10)
        self.btn_replace = ctk.CTkButton(master=self.navbar, text='Replace Logo', command=self.replace_logo)
        self.btn_replace.grid(row=3, column=0, sticky=ctk.NW, padx=10, pady=10)

        # Add toggle for Appearance
        self.appearance_mode_label = ctk.CTkLabel(self.navbar, text="Appearance Mode:", anchor="w")
        self.appearance_mode_label.grid(row=5, column=0, padx=20, pady=(10, 0))
        self.appearance_mode_options = ctk.CTkOptionMenu(self.navbar,
                                                         values=["Light", "Dark", "System"],
                                                         command=self.change_appearance_mode)
        self.appearance_mode_options.grid(row=6, column=0, padx=20, pady=(10, 10))

        # Add Image Frame
        self.image_label = ctk.CTkLabel(self, text='')
        self.image_label.grid(row=0, column=1, sticky=ctk.NSEW, padx=(40, 40), pady=(70, 70))

        """
        # Build Waiting Dialogs
        self.waiting_dialog = tk.Toplevel(self.root)
        self.waiting_dialog.title("Waiting..")
        self.waiting_dialog.geometry("250x50")
        self.waiting_dialog.lift()
        self.waiting_dialog.withdraw()
        self.waiting_dialog_label = ttk.Label(self.waiting_dialog, text="Please wait while the image is being processed")
        """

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

    def replace_logo(self):
        pass

    def change_appearance_mode(self, mode):
        """ Changes the appearance mode of the UI. """
        ctk.set_appearance_mode(mode)

    def display_img(self, image):
        """ Displays the image in the UI. """
        ctk_img = ctk.CTkImage(image, size=(1280, 720))
        self.image_label.configure(image=ctk_img)


if __name__ == '__main__':
    app = ReBrand()
    app.mainloop()
