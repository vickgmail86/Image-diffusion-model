
import os
import threading
import platform
from pathlib import Path
from datetime import datetime
from io import BytesIO

import numpy as np
from PIL import Image as PILImage


from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.core.image import Image as CoreImage
from kivy.metrics import dp
from kivy.graphics import Color, RoundedRectangle
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.image import Image
from kivy.uix.scrollview import ScrollView

# Import your EXISTING AI generation function
from run import run


# ==========================================
# APP SETTINGS
# ==========================================

Window.clearcolor = (0.025, 0.035, 0.065, 1)

APP_NAME = "JARVIS IMAGE STUDIO"


# ==========================================
# FIND DEVICE PICTURES FOLDER
# ==========================================

def get_pictures_folder():

    home = Path.home()

    # Android
    if platform.system() == "Linux" and "ANDROID_ARGUMENT" in os.environ:
        folder = Path("/storage/emulated/0/Pictures/JARVIS")

    # Windows, Linux and macOS
    else:
        pictures = home / "Pictures"

        if not pictures.exists():
            pictures = home / "Images"

        folder = pictures / "JARVIS"

    folder.mkdir(parents=True, exist_ok=True)

    return folder


# ==========================================
# MAIN APP
# ==========================================

class JarvisImageStudio(App):

    def build(self):

        self.title = APP_NAME
        self.generating = False
        self.last_image_path = None

        self.save_folder = get_pictures_folder()

        # Main screen
        main = BoxLayout(
            orientation="vertical",
            padding=dp(18),
            spacing=dp(14)
        )

        # ==================================
        # HEADER
        # ==================================

        header = BoxLayout(
            orientation="vertical",
            size_hint_y=None,
            height=dp(75),
            spacing=dp(3)
        )

        header.add_widget(Label(
            text="[b]JARVIS[/b] [color=39BFFF]IMAGE STUDIO[/color]",
            markup=True,
            font_size="25sp",
            color=(1, 1, 1, 1),
            halign="left"
        ))

        header.add_widget(Label(
            text="LOCAL AI IMAGE GENERATION",
            font_size="11sp",
            color=(0.5, 0.65, 0.85, 1),
            halign="left"
        ))

        main.add_widget(header)

        # ==================================
        # PROMPT AREA
        # ==================================

        main.add_widget(Label(
            text="WHAT DO YOU WANT TO CREATE?",
            size_hint_y=None,
            height=dp(28),
            font_size="13sp",
            bold=True,
            color=(0.35, 0.75, 1, 1),
            halign="left"
        ))

        self.prompt = TextInput(
            hint_text="Describe your image...",
            multiline=True,
            size_hint_y=None,
            height=dp(115),
            font_size="15sp",
            padding=dp(14),
            background_color=(0.075, 0.10, 0.16, 1),
            foreground_color=(1, 1, 1, 1),
            hint_text_color=(0.5, 0.58, 0.7, 1),
            cursor_color=(0.2, 0.7, 1, 1)
        )

        main.add_widget(self.prompt)

        # ==================================
        # GENERATE BUTTON
        # ==================================

        self.generate_button = Button(
            text="✦   GENERATE IMAGE",
            size_hint_y=None,
            height=dp(55),
            background_normal="",
            background_color=(0.05, 0.38, 0.78, 1),
            color=(1, 1, 1, 1),
            bold=True,
            font_size="16sp"
        )

        self.generate_button.bind(
            on_press=self.start_generation
        )

        main.add_widget(self.generate_button)

        # ==================================
        # IMAGE PREVIEW CARD
        # ==================================

        preview_card = BoxLayout(
            orientation="vertical",
            padding=dp(10),
            spacing=dp(8)
        )

        with preview_card.canvas.before:
            Color(0.07, 0.09, 0.14, 1)

            self.card_background = RoundedRectangle(
                pos=preview_card.pos,
                size=preview_card.size,
                radius=[dp(16)]
            )

        preview_card.bind(
            pos=self.update_card,
            size=self.update_card
        )

        self.preview = Image(
            allow_stretch=True,
            keep_ratio=True
        )

        preview_card.add_widget(self.preview)

        main.add_widget(preview_card)

        # ==================================
        # STATUS
        # ==================================

        self.status = Label(
            text="SYSTEM READY  •  WAITING FOR PROMPT",
            size_hint_y=None,
            height=dp(35),
            font_size="12sp",
            color=(0.3, 0.8, 1, 1)
        )

        main.add_widget(self.status)

        # ==================================
        # SAVE LOCATION
        # ==================================

        self.location = Label(
            text="SAVE LOCATION: " + str(self.save_folder),
            size_hint_y=None,
            height=dp(45),
            font_size="10sp",
            color=(0.55, 0.65, 0.78, 1)
        )

        main.add_widget(self.location)

        return main

    # ======================================
    # CARD BACKGROUND
    # ======================================

    def update_card(self, widget, value):

        self.card_background.pos = widget.pos
        self.card_background.size = widget.size

    # ======================================
    # START GENERATION
    # ======================================

    def start_generation(self, instance):

        prompt_text = self.prompt.text.strip()

        if not prompt_text:

            self.status.text = "PLEASE ENTER A PROMPT"
            return

        if self.generating:
            return

        self.generating = True

        self.generate_button.disabled = True
        self.generate_button.text = "GENERATING..."

        self.status.text = "JARVIS IS CREATING YOUR IMAGE..."

        threading.Thread(
            target=self.generate_image,
            args=(prompt_text,),
            daemon=True
        ).start()

    # ======================================
    # GENERATE IMAGE USING run.py
    # ======================================

    def generate_image(self, prompt_text):

        try:

            # Calls your existing function:
            # def run(prompt):

            result = run(prompt_text)

            # Convert result into PIL Image

            if isinstance(result, PILImage.Image):

                image = result.convert("RGB")

            elif isinstance(result, np.ndarray):

                array = result

                if array.dtype != np.uint8:

                    if array.max() <= 1:
                        array = array * 255

                    array = np.clip(
                        array, 0, 255
                    ).astype(np.uint8)

                image = PILImage.fromarray(array).convert("RGB")

            else:

                raise TypeError(
                    "run(prompt) must return a PIL Image "
                    "or NumPy image array. "
                    f"Received: {type(result).__name__}"
                )

            # ==================================
            # AUTOMATIC SAVE
            # ==================================

            filename = datetime.now().strftime(
                "JARVIS_%Y%m%d_%H%M%S_%f.png"
            )

            image_path = self.save_folder / filename

            image.save(image_path, format="PNG")

            # ==================================
            # PREPARE PREVIEW
            # ==================================

            buffer = BytesIO()

            image.save(buffer, format="PNG")

            image_data = buffer.getvalue()

            Clock.schedule_once(
                lambda dt: self.show_image(
                    image_data,
                    str(image_path)
                )
            )

        except Exception as error:

            message = str(error)

            Clock.schedule_once(
                lambda dt: self.show_error(message)
            )

    # ======================================
    # DISPLAY IMAGE
    # ======================================

    def show_image(self, image_data, image_path):

        texture = CoreImage(
            BytesIO(image_data),
            ext="png"
        ).texture

        self.preview.texture = texture

        self.last_image_path = image_path

        self.status.text = "IMAGE CREATED SUCCESSFULLY"

        self.location.text = "SAVED TO: " + image_path

        self.generating = False

        self.generate_button.disabled = False
        self.generate_button.text = "✦   GENERATE IMAGE"

    # ======================================
    # ERROR HANDLING
    # ======================================

    def show_error(self, error):

        self.status.text = "GENERATION FAILED: " + error

        self.generating = False

        self.generate_button.disabled = False
        self.generate_button.text = "✦   GENERATE IMAGE"


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    JarvisImageStudio().run()
