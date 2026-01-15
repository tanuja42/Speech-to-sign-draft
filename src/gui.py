"""
GUI Application for Speech-to-Sign Language Translation
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageSequence
import os
import threading
from predict import SignLanguagePredictor


class SignLanguageTranslatorGUI:
    """
    GUI Application for real-time speech-to-sign language translation
    """
    
    def __init__(self, root):
        self.root = root
        self.root.title("Telugu Speech to ISL Translator")
        self.root.geometry("1000x700")
        self.root.resizable(True, True)
        
        # Initialize predictor
        self.predictor = None
        self.current_gif = None
        self.gif_frames = []
        self.current_frame = 0
        self.animation_running = False
        
        # Setup GUI
        self.setup_styles()
        self.create_widgets()
        self.initialize_predictor()
    
    def setup_styles(self):
        """Setup custom styles"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure colors
        self.bg_color = '#f0f0f0'
        self.primary_color = '#2196F3'
        self.success_color = '#4CAF50'
        self.error_color = '#f44336'
        
        self.root.configure(bg=self.bg_color)
    
    def create_widgets(self):
        """Create GUI widgets"""
        # Title
        title_frame = tk.Frame(self.root, bg=self.primary_color, height=80)
        title_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = tk.Label(
            title_frame,
            text="Telugu Speech to ISL Translator",
            font=('Arial', 24, 'bold'),
            bg=self.primary_color,
            fg='white'
        )
        title_label.pack(pady=20)
        
        # Main container
        main_container = tk.Frame(self.root, bg=self.bg_color)
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Left panel - Controls
        left_panel = tk.Frame(main_container, bg=self.bg_color, width=400)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        
        # File selection
        file_frame = tk.LabelFrame(
            left_panel,
            text="Audio File",
            font=('Arial', 12, 'bold'),
            bg=self.bg_color,
            padx=10,
            pady=10
        )
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.file_path_var = tk.StringVar()
        file_entry = tk.Entry(
            file_frame,
            textvariable=self.file_path_var,
            font=('Arial', 10),
            state='readonly'
        )
        file_entry.pack(fill=tk.X, pady=(0, 10))
        
        browse_btn = tk.Button(
            file_frame,
            text="Browse Audio File",
            command=self.browse_file,
            bg=self.primary_color,
            fg='white',
            font=('Arial', 10, 'bold'),
            cursor='hand2',
            relief=tk.FLAT,
            padx=20,
            pady=10
        )
        browse_btn.pack()
        
        # Translate button
        self.translate_btn = tk.Button(
            left_panel,
            text="Translate to ISL",
            command=self.translate_audio,
            bg=self.success_color,
            fg='white',
            font=('Arial', 14, 'bold'),
            cursor='hand2',
            relief=tk.FLAT,
            padx=30,
            pady=15,
            state=tk.DISABLED
        )
        self.translate_btn.pack(pady=20)
        
        # Results frame
        results_frame = tk.LabelFrame(
            left_panel,
            text="Translation Results",
            font=('Arial', 12, 'bold'),
            bg=self.bg_color,
            padx=10,
            pady=10
        )
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        # Predicted text
        tk.Label(
            results_frame,
            text="Predicted Sign:",
            font=('Arial', 10, 'bold'),
            bg=self.bg_color
        ).pack(anchor=tk.W)
        
        self.predicted_label = tk.Label(
            results_frame,
            text="---",
            font=('Arial', 16, 'bold'),
            bg=self.bg_color,
            fg=self.primary_color
        )
        self.predicted_label.pack(anchor=tk.W, pady=(0, 10))
        
        # Top predictions
        tk.Label(
            results_frame,
            text="Top Predictions:",
            font=('Arial', 10, 'bold'),
            bg=self.bg_color
        ).pack(anchor=tk.W, pady=(10, 5))
        
        self.predictions_text = tk.Text(
            results_frame,
            height=6,
            font=('Arial', 10),
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.predictions_text.pack(fill=tk.BOTH, expand=True)
        
        # Right panel - GIF Display
        right_panel = tk.Frame(main_container, bg=self.bg_color)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        display_frame = tk.LabelFrame(
            right_panel,
            text="ISL Animation",
            font=('Arial', 12, 'bold'),
            bg=self.bg_color,
            padx=10,
            pady=10
        )
        display_frame.pack(fill=tk.BOTH, expand=True)
        
        self.gif_label = tk.Label(
            display_frame,
            text="Translation will appear here",
            font=('Arial', 14),
            bg='white',
            relief=tk.SUNKEN
        )
        self.gif_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=('Arial', 10),
            bg='#e0e0e0',
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def initialize_predictor(self):
        """Initialize the predictor model"""
        try:
            self.status_var.set("Loading model...")
            self.predictor = SignLanguagePredictor(
                model_path='models/saved_models/best_model.h5',
                label_mapping_path='models/saved_models/label_mapping.json',
                gif_folder='data/gifs'
            )
            self.status_var.set("Model loaded successfully - Ready")
            messagebox.showinfo("Success", "Model loaded successfully!")
        except Exception as e:
            self.status_var.set("Error loading model")
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
    
    def browse_file(self):
        """Browse for audio file"""
        filename = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[
                ("Audio Files", "*.wav *.mp3 *.flac"),
                ("All Files", "*.*")
            ]
        )
        
        if filename:
            self.file_path_var.set(filename)
            self.translate_btn.config(state=tk.NORMAL)
            self.status_var.set(f"Selected: {os.path.basename(filename)}")
    
    def translate_audio(self):
        """Translate audio to sign language"""
        audio_path = self.file_path_var.get()
        
        if not audio_path or not os.path.exists(audio_path):
            messagebox.showerror("Error", "Please select a valid audio file")
            return
        
        if self.predictor is None:
            messagebox.showerror("Error", "Model not loaded")
            return
        
        # Run translation in separate thread
        self.translate_btn.config(state=tk.DISABLED)
        self.status_var.set("Translating...")
        
        thread = threading.Thread(target=self._translate_thread, args=(audio_path,))
        thread.start()
    
    def _translate_thread(self, audio_path):
        """Translation thread"""
        try:
            result = self.predictor.predict_and_match_gif(audio_path)
            
            # Update GUI in main thread
            self.root.after(0, self._update_results, result)
        except Exception as e:
            self.root.after(0, self._show_error, str(e))
    
    def _update_results(self, result):
        """Update GUI with results"""
        if result['status'] == 'success':
            # Update predicted label
            self.predicted_label.config(text=result['predicted_label'])
            
            # Update top predictions
            self.predictions_text.config(state=tk.NORMAL)
            self.predictions_text.delete(1.0, tk.END)
            
            for i, (label, conf) in enumerate(result['top_predictions'], 1):
                self.predictions_text.insert(
                    tk.END,
                    f"{i}. {label}: {conf*100:.2f}%\n"
                )
            
            self.predictions_text.config(state=tk.DISABLED)
            
            # Display GIF or alphabetic representation
            if result['gif_found']:
                self.load_and_display_gif(result['gif_path'])
                self.status_var.set("Translation complete - GIF displayed")
            else:
                self.display_alphabetic(result['predicted_label'])
                self.status_var.set("Translation complete - Alphabetic display")
        else:
            self._show_error(result.get('message', 'Unknown error'))
        
        self.translate_btn.config(state=tk.NORMAL)
    
    def _show_error(self, error_message):
        """Show error message"""
        messagebox.showerror("Translation Error", error_message)
        self.status_var.set("Error during translation")
        self.translate_btn.config(state=tk.NORMAL)
    
    def load_and_display_gif(self, gif_path):
        """Load and display GIF animation"""
        try:
            self.animation_running = False
            self.gif_frames = []
            
            # Load GIF
            gif = Image.open(gif_path)
            
            # Extract frames
            for frame in ImageSequence.Iterator(gif):
                frame = frame.copy()
                frame = frame.resize((400, 400), Image.Resampling.LANCZOS)
                self.gif_frames.append(ImageTk.PhotoImage(frame))
            
            self.current_frame = 0
            self.animation_running = True
            self.animate_gif()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load GIF: {str(e)}")
    
    def animate_gif(self):
        """Animate GIF"""
        if self.animation_running and self.gif_frames:
            frame = self.gif_frames[self.current_frame]
            self.gif_label.config(image=frame)
            self.current_frame = (self.current_frame + 1) % len(self.gif_frames)
            self.root.after(100, self.animate_gif)
    
    def display_alphabetic(self, text):
        """Display alphabetic ISL representation"""
        self.animation_running = False
        
        # Get alphabetic representation
        isl_chars = self.predictor.get_alphabetic_representation(text)
        display_text = " - ".join(isl_chars)
        
        self.gif_label.config(
            text=f"Alphabetic ISL:\n\n{display_text}",
            font=('Arial', 12, 'bold'),
            wraplength=380
        )


def main():
    """Main function"""
    root = tk.Tk()
    app = SignLanguageTranslatorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()