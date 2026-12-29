import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from src.scripts.inference import inference

file_path = ""
current_photo = None


def browse_file():
    global file_path
    selected = filedialog.askopenfilename(
        title="Select a file",
        filetypes=(("Image files", "*.jpg *.jpeg *.png"),),
    )
    if selected:
        file_path = selected
        path_var.set(file_path)
        status_var.set("Ready to infer.")


def infer():
    if not file_path:
        messagebox.showwarning("No file selected", "Please choose an image first.")
        return

    if not Path(file_path).exists():
        messagebox.showerror("File not found", f"Selected image does not exist:\n{file_path}")
        return

    browse_btn.config(state=tk.DISABLED)
    inference_btn.config(state=tk.DISABLED)
    status_var.set("Running inference...")

    threading.Thread(target=_run_inference, args=(file_path,), daemon=True).start()


def _run_inference(target_path: str):
    try:
        output_path = inference(target_path)["out_path"]
        root.after(0, _display_result, output_path)
    except Exception as exc:
        root.after(0, _handle_error, str(exc))


def _display_result(output_path: str):
    global current_photo
    out_file = Path(output_path)

    if not out_file.exists():
        _handle_error(f"Predicted image not found at:\n{output_path}")
        return

    img = Image.open(out_file)
    # Fit inside remaining window area below the toolbar
    max_w = max(root.winfo_width() - 20, 200)
    max_h = max(root.winfo_height() - 95, 200)
    img.thumbnail((max_w, max_h))

    current_photo = ImageTk.PhotoImage(img)
    image_label.config(image=current_photo, text="")
    status_var.set(f"Loaded prediction: {out_file.name}")
    _set_buttons_enabled(True)


def _handle_error(message: str):
    status_var.set("Inference failed.")
    _set_buttons_enabled(True)
    messagebox.showerror("Inference Error", message)


def _set_buttons_enabled(enabled: bool):
    state = tk.NORMAL if enabled else tk.DISABLED
    browse_btn.config(state=state)
    inference_btn.config(state=state)


root = tk.Tk()
root.title("RoadSight")
root.geometry("640x480")

path_var = tk.StringVar()
status_var = tk.StringVar(value="Select an image to begin.")

# Top bar: path input + action buttons
top_bar = tk.Frame(root)
top_bar.pack(fill=tk.X, padx=10, pady=(12, 4))

entry = tk.Entry(top_bar, textvariable=path_var, width=45, state="readonly")
entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

browse_btn = tk.Button(top_bar, text="Browse...", command=browse_file)
browse_btn.pack(side=tk.LEFT, padx=(0, 6))

inference_btn = tk.Button(top_bar, text="Infer", command=infer)
inference_btn.pack(side=tk.LEFT)

# Status line
tk.Label(root, textvariable=status_var, anchor="w").pack(fill=tk.X, padx=10, pady=(0, 6))

# Predicted image canvas
image_label = tk.Label(root, bg="#1e1e1e", text="Predicted image will appear here", fg="#cccccc")
image_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

root.mainloop()