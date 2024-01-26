from tkinter import simpledialog, colorchooser

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image
from customtkinter import filedialog

import usage as usg

ctk.set_appearance_mode('system')
file_path = None


class ReBrand(ctk.CTk):
    """ Class that realizes the User-Interface for the "ReBrand"-Application. """
    def __init__(self):
        super().__init__()

        # Initialize Image Placeholders
        self.ctk_img = None
        self.processed_img = None
        self.already_marked = False

        # Configure UI Window
        self.title("ReBrand")
        self.geometry("1600x900")
        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure(2, weight=0)
        self.grid_rowconfigure((0, 1, 2, 3, 4), weight=1)

        # Define Navigation Bar
        self.navbar = ctk.CTkFrame(self, corner_radius=0)
        self.navbar.grid(row=0, column=0, rowspan=5, sticky=ctk.NSEW)
        self.navbar.grid_rowconfigure(5, weight=1)

        # Add Content to Navigation Bar
        self.navbar_label = ctk.CTkLabel(master=self.navbar, text='Change the Logos\ninside an Image',
                                         font=('Arial', 20, 'bold'))
        self.navbar_label.grid(row=0, column=0, sticky=ctk.NSEW, padx=10, pady=(20, 10))
        self.btn_import = ctk.CTkButton(master=self.navbar, text='Import Image', command=self.open_file)
        self.btn_import.grid(row=1, column=0, sticky=ctk.N, padx=10, pady=10)
        self.btn_mark = ctk.CTkButton(master=self.navbar, text='Mark Logo', command=self.mark_logo)
        self.btn_mark.grid(row=2, column=0, sticky=ctk.N, padx=10, pady=10)
        self.btn_replace = ctk.CTkButton(master=self.navbar, text='Replace Logo', command=self.replace_logo, state='disabled')
        self.btn_replace.grid(row=3, column=0, sticky=ctk.N, padx=10, pady=10)
        self.btn_save_img = ctk.CTkButton(master=self.navbar, text='Save Image', command=self.save_image)
        self.btn_save_img.grid(row=4, column=0, sticky=ctk.N, padx=10, pady=10)

        self.my_logo_text = ctk.CTkEntry(master=self.navbar, placeholder_text="Enter your text here")
        self.my_logo_text.insert(0, "ReBrand")
        self.my_logo_text.grid(row=5, column=0, sticky=ctk.N, padx=10, pady=10)

        self.selected_color = (255, 0, 0)
        self.color_select_btn = ctk.CTkButton(master=self.navbar, text='Select Logo-Color', command=self.select_color)
        self.color_select_btn.grid(row=6, column=0, sticky=ctk.N, padx=10, pady=10)

        self.threshold_label = ctk.CTkLabel(self.navbar, text="Confidence Threshold:", anchor="w")
        self.threshold_label.grid(row=7, column=0, padx=20, pady=(10, 0))
        self.thresh_frame = ctk.CTkFrame(self.navbar, corner_radius=0, fg_color="transparent")
        self.thresh_frame.grid(row=8, column=0, padx=20, pady=(0, 10))
        self.threshold = ctk.CTkSlider(master=self.thresh_frame, from_=0, to=1, number_of_steps=100, width=130,
                                         command=self.on_thresh_change)
        self.threshold.grid(row=0, column=0, padx=(0, 10), pady=5)
        self.threshold_label2 = ctk.CTkLabel(self.thresh_frame, text="0.30", anchor="w")
        self.threshold_label2.grid(row=0, column=1, padx=(10, 0), pady=5)
        self.threshold.set(0.3)

        # Add toggle for Appearance
        self.appearance_mode_label = ctk.CTkLabel(self.navbar, text="Appearance Mode:", anchor="w")
        self.appearance_mode_label.grid(row=9, column=0, padx=20, pady=(10, 10))
        self.appearance_mode_options = ctk.CTkOptionMenu(self.navbar,
                                                         values=["Light", "Dark"] if ctk.get_appearance_mode() == "Light" else ["Dark", "Light"],
                                                         command=ctk.set_appearance_mode)
        self.appearance_mode_options.grid(row=10, column=0, padx=20, pady=(10, 10))

        # Add Image Frame
        self.image_label = ctk.CTkLabel(self, text='')
        self.image_label.grid(row=3, column=1, sticky=ctk.NSEW, padx=(40, 40), pady=(70, 70))

    def on_thresh_change(self, _):
        self.threshold_label2.configure(text="%.2f" % self.threshold.get())
        if self.already_marked:
            self.mark_logo()

    def select_color(self):
        color_code, _ = colorchooser.askcolor(initialcolor=self.selected_color)
        if color_code:
            self.selected_color = color_code

    def open_file(self):
        """ Opens a file dialog to import an image. """
        global file_path

        file_path = filedialog.askopenfilename(title='Select file to import',
                                               filetypes=[("Image files", "*.png;*.jpg;*.jpeg")])
        if file_path:
            self.btn_replace.configure(state='disabled')
            print(f"Selected file: {file_path}")
            self.ctk_img = Image.open(file_path)
            self.boxes, self.conf_scores = None, None
            self.already_marked = False
            self.processed_img = self.ctk_img
            self.display_img(self.ctk_img)

    def save_image(self):
        """ Saves the current image to disk. """
        global file_path

        if not hasattr(self, 'processed_img') or self.processed_img is None:
            print("No image available!")
            return

        file_path = filedialog.asksaveasfilename(defaultextension=".png",
                                                 filetypes=[("Image files", "*.png;*.jpg;*.jpeg")])
        if file_path:
            self.processed_img.save(file_path)
            print(f'Image saved to: {file_path}')

    def mark_logo(self):
        """
            Takes the image gotten from import file and passes it into the logo detection `usage.py`.
            Gets the image with the marked logo from the detection and displays it in the UI.
        """
        global file_path

        if file_path:
            imagearray, self.boxes, self.conf_scores = usg.mark_image(file_path, self.threshold.get())
            # Draw bounding boxes
            for i in range(len(self.boxes)):
                xmin, ymin, xmax, ymax = np.asarray(self.boxes[i]).astype(np.int32)

                cv2.rectangle(imagearray, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2)
                # write the score on the image
                cv2.putText(imagearray, str(self.conf_scores[i].numpy()), (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 0, 0), 1)
            self.processed_img = Image.fromarray(imagearray)
            self.display_img(self.processed_img)
            self.btn_replace.configure(state='normal')
            self.already_marked = True

    def replace_logo(self):
        """ Passes the imported image into the logo detection and applies a WhiteNoise Blur on the found logos. """
        global file_path
        text = self.my_logo_text.get()
        color = self.selected_color
        if file_path:
            self.processed_img = Image.fromarray(usg.blur_logos(file_path, text, color, self.boxes))
            self.display_img(self.processed_img)

    def display_img(self, image):
        """
        Displays and scales the image in the UI.
        The image is scaled in a 16:9 ratio with a maximum size of 1280x720 pixels.
        """
        max_width = 1280
        max_height = 720
        width_ratio = max_width / image.width
        height_ratio = max_height / image.height
        scaling_factor = min(width_ratio, height_ratio)
        new_width = int(image.width * scaling_factor)
        new_height = int(image.height * scaling_factor)

        self.ctk_img = ctk.CTkImage(image, size=(new_width, new_height))
        self.image_label.configure(image=self.ctk_img)


if __name__ == '__main__':
    app = ReBrand()
    usg.init_model()
    app.mainloop()
