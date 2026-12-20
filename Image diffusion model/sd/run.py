import os
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPTokenizer


import model_loader
import pipeline
prompt = (
    #"A cat stretching on the floor, highly detailed, "
    #"ultra sharp, cinematic, 100mm lens, 8k resolution."
    'A poster of ironman and blackpanther fighting in a new movie',
    "ultra sharp, cinematic, 100mm lens, 8k resolution."
)

def run(prompt):

 
# ============================================================
# 1. DEVICE
# ============================================================

    DEVICE = "cpu"

    ALLOW_CUDA = False
    ALLOW_MPS = False

    if torch.cuda.is_available() and ALLOW_CUDA:
        DEVICE = "cuda"

    elif (
        getattr(torch, "has_mps", False)
        or hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ) and ALLOW_MPS:
        DEVICE = "mps"

    print("=" * 60)
    print(f"Using device: {DEVICE}")
    print("=" * 60)


    # ============================================================
    # 2. FIND PROJECT ROOT
    # ============================================================

    CURRENT_DIR = Path.cwd()

    print("\nCurrent working directory:")
    print(CURRENT_DIR)


    # ============================================================
    # 3. FIND THE DATA FOLDER
    # ============================================================

    possible_data_folders = [
        CURRENT_DIR / "data",
        CURRENT_DIR.parent / "data",
        CURRENT_DIR.parent.parent / "data",
    ]

    DATA_DIR = None

    for folder in possible_data_folders:
        if folder.exists() and folder.is_dir():
            DATA_DIR = folder
            break


    # If the normal locations didn't work, search nearby.
    if DATA_DIR is None:

        print("\nSearching for the data folder...")

        search_roots = [
            CURRENT_DIR,
            CURRENT_DIR.parent,
            CURRENT_DIR.parent.parent,
        ]

        for root in search_roots:

            for folder in root.glob("**/data"):

                if folder.is_dir():

                    checkpoint_test = folder / "v1-5-pruned-emaonly.ckpt"

                    if checkpoint_test.exists():
                        DATA_DIR = folder
                        break

            if DATA_DIR is not None:
                break


    # ============================================================
    # 4. CHECK DATA FOLDER
    # ============================================================

    if DATA_DIR is None:

        print("\nERROR: Could not find the data folder.")

        print("\nYour project should look approximately like this:")
        print("""
    Image Diffusion Model/
    │
    ├── data/
    │   ├── v1-5-pruned-emaonly.ckpt
    │   ├── vocab.json
    │   └── merges.txt
    │
    └── sd/
        ├── demo.ipynb
        ├── model_loader.py
        ├── model_converter.py
        ├── pipeline.py
        └── ...
    """)

        raise FileNotFoundError(
            "Could not find the data folder containing the Stable Diffusion files."
        )


    print("\nData folder found:")
    print(DATA_DIR)


    # ============================================================
    # 5. FIND CHECKPOINT
    # ============================================================

    MODEL_FILE = DATA_DIR / "v1-5-pruned-emaonly.ckpt"

    print("\nChecking checkpoint:")
    print(MODEL_FILE)


    if not MODEL_FILE.exists():

        print("\nERROR: Checkpoint was not found.")

        print("\nFiles currently inside the data folder:")

        for item in DATA_DIR.iterdir():
            print(" -", item.name)

        raise FileNotFoundError(
            f"\nCheckpoint not found:\n{MODEL_FILE}\n\n"
            "Make sure the file is named exactly:\n"
            "v1-5-pruned-emaonly.ckpt"
        )


    # ============================================================
    # 6. FIND TOKENIZER FILES
    # ============================================================

    VOCAB_FILE = DATA_DIR / "vocab.json"
    MERGES_FILE = DATA_DIR / "merges.txt"


    print("\nChecking tokenizer files...")
    print("vocab.json :", VOCAB_FILE)
    print("merges.txt :", MERGES_FILE)


    if not VOCAB_FILE.exists():

        raise FileNotFoundError(
            f"\nvocab.json was not found at:\n{VOCAB_FILE}"
        )


    if not MERGES_FILE.exists():

        raise FileNotFoundError(
            f"\nmerges.txt was not found at:\n{MERGES_FILE}"
        )


    # ============================================================
    # 7. DISPLAY FILE SIZES
    # ============================================================

    print("\nFile information:")

    model_size_gb = MODEL_FILE.stat().st_size / (1024 ** 3)

    print(f"Checkpoint size: {model_size_gb:.2f} GB")
    print(f"vocab.json size: {VOCAB_FILE.stat().st_size / 1024:.2f} KB")
    print(f"merges.txt size: {MERGES_FILE.stat().st_size / 1024:.2f} KB")


    # ============================================================
    # 8. LOAD TOKENIZER
    # ============================================================

    print("\nLoading CLIP tokenizer...")

    tokenizer = CLIPTokenizer(
        vocab_file=str(VOCAB_FILE),
        merges_file=str(MERGES_FILE)
    )

    print("Tokenizer loaded successfully.")


    # ============================================================
    # 9. LOAD STABLE DIFFUSION MODEL
    # ============================================================

    print("\nLoading Stable Diffusion checkpoint...")
    print("This can take a while because the checkpoint is several GB.")
    print("Please wait...")
    print()

    models = model_loader.preload_models_from_standard_weights(
        str(MODEL_FILE),
        DEVICE
    )

    print("\nStable Diffusion model loaded successfully!")


    # ============================================================
    # 10. TEXT TO IMAGE SETTINGS
    # ============================================================

    prompt = (
        #"A cat stretching on the floor, highly detailed, "
        #"ultra sharp, cinematic, 100mm lens, 8k resolution."
        'A poster of ironman and blackpanther fighting in a new movie',
        "ultra sharp, cinematic, 100mm lens, 8k resolution."
    )

    uncond_prompt = ""

    do_cfg = True

    cfg_scale = 8


    # ============================================================
    # 11. IMAGE TO IMAGE SETTINGS
    # ============================================================

    input_image = None

    image_path = DATA_DIR.parent / "images" / "dog.jpg"

    # If you want image-to-image later, uncomment:
    #
    # input_image = Image.open(image_path)
    #
    # Make sure dog.jpg actually exists.

    strength = 0.9


    # ============================================================
    # 12. SAMPLER SETTINGS
    # ============================================================

    sampler = "ddpm"

    num_inference_steps = 50

    seed = 42


    # ============================================================
    # 13. GENERATE IMAGE
    # ============================================================

    print("\nGenerating image...")
    print(f"Prompt: {prompt}")
    print(f"Steps: {num_inference_steps}")
    print(f"Seed: {seed}")
    print()

    output_image = pipeline.generate(
        prompt=prompt,
        uncond_prompt=uncond_prompt,
        input_image=input_image,
        strength=strength,
        do_cfg=do_cfg,
        cfg_scale=cfg_scale,
        sampler_name=sampler,
        n_inference_steps=num_inference_steps,
        seed=seed,
        models=models,
        device=DEVICE,
        idle_device="cpu",
        tokenizer=tokenizer,
    )


    # ============================================================
    # 14. DISPLAY IMAGE
    # ============================================================

    print("\nImage generated successfully!")

    Image.fromarray(output_image)
    image=Image.fromarray(output_image)

    import os
    os.makedirs("outputs", exist_ok=True)

    image.save("outputs/"+"prompt"+".png")

    print("Image saved successfully in the outputs folder!")

run(prompt)