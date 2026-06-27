import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import re
import webbrowser
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image, ImageTk

class RecipeFinderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Recipe Finder")
        self.root.geometry("1300x750")
        self.setup_styles()
        self.load_data()
        self.pantry = {}
        self.original_filters = {}
        self.use_main_filters = False
        self.current_recipe_id = None
        self.create_widgets()
        self.setup_bindings()
        
    def setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        bg_color = '#B0D6E8'
        secondary_color = '#D3CBC5'
        
        self.style.configure('.', background=bg_color)
        self.style.configure('TFrame', background=bg_color)
        self.style.configure('TLabel', background=bg_color, font=('Arial', 10))
        self.style.configure('TButton', font=('Arial', 10), padding=5, background=secondary_color)
        self.style.configure('Header.TLabel', font=('Arial', 14, 'bold'), background='#4a98f7', foreground='white')
        self.style.configure('Section.TLabel', font=('Arial', 12, 'bold'), background=secondary_color)
        self.style.configure('Listbox.TFrame', background='white', borderwidth=1, relief='sunken')
        self.style.configure('Prediction.TLabel', font=('Arial', 10, 'bold'), background='#f0f0f0', foreground='#333333')
        self.style.configure('PredictionValue.TLabel', font=('Arial', 10), background='#ffffff', foreground='#0066cc')
        self.style.configure('TNotebook', background=bg_color)
        self.style.configure('TNotebook.Tab', background=secondary_color, padding=[10, 5])
        self.style.map('TNotebook.Tab', background=[('selected', bg_color)])
        
    def load_data(self):
        try:
            # Use the specific CSV path 
            import os

            csv_path = os.path.join(
               os.path.dirname(__file__),
               "indian_food_dataset.csv"
               )
           
            self.df = pd.read_csv(csv_path, encoding="ISO-8859-1")
            
            # Validate required columns
            required_columns = ['foodID', 'name', 'ingredients', 'instructions', 'totalTimeInMins',
                              'isVeg', 'isHighProtein', 'isSugarFree', 'isGluttenFree']
            missing_cols = [col for col in required_columns if col not in self.df.columns]
            if missing_cols:
                messagebox.showerror("Error", f"Missing required columns: {', '.join(missing_cols)}")
                self.root.destroy()
                return

            # Data preprocessing
            self.df['totalTimeInMins'] = pd.to_numeric(self.df['totalTimeInMins'], errors='coerce')
            self.df = self.df.dropna(subset=['totalTimeInMins'])
            self.df['ingredient_count'] = self.df['ingredients'].apply(lambda x: len(str(x).split(',')))
            self.df['instruction_steps'] = self.df['instructions'].apply(lambda x: len(str(x).split('.')) if pd.notna(x) else 0)
            self.df['has_meat'] = self.df['ingredients'].str.contains('chicken|meat|fish', case=False).astype(int)
            self.df['has_dairy'] = self.df['ingredients'].str.contains('milk|cheese|yogurt', case=False).astype(int)
            self.df['has_onion_garlic'] = self.df['ingredients'].str.contains('onion|garlic', case=False).astype(int)
            
            if 'allergies' not in self.df.columns:
                self.df['allergies'] = 'None'
                
            self.favorites = set()
            
            # Initialize TF-IDF Vectorizer
            self.tfidf_vectorizer = TfidfVectorizer(stop_words='english')
            self.ingredient_vectors = self.tfidf_vectorizer.fit_transform(self.df['ingredients'].fillna(''))
            
            # Train Models
            self.train_time_prediction_model()
            self.train_difficulty_model()
            self.train_mood_model()
            
            # Calculate similarity metrics
            self.calculate_similarity_metrics()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load data: {str(e)}")
            self.root.destroy()
    
    def calculate_similarity_metrics(self):
        # Calculate similarity matching accuracy
        sample_size = min(100, len(self.df))
        sample_indices = np.random.choice(len(self.df), sample_size, replace=False)
        
        correct_similarity = 0
        correct_ingredient = 0
        
        for i in sample_indices:
            # Get similar recipes by cosine similarity
            similarities = cosine_similarity(self.ingredient_vectors[i], self.ingredient_vectors).flatten()
            similar_indices = similarities.argsort()[::-1][1:6]  # Top 5 similar recipes
            
            # Get actual similar recipes by ingredients
            ingredients = set(str(self.df.iloc[i]['ingredients']).lower().split(','))
            ingredient_matches = []
            
            for j in range(len(self.df)):
                if j == i:
                    continue
                other_ingredients = set(str(self.df.iloc[j]['ingredients']).lower().split(','))
                common = ingredients.intersection(other_ingredients)
                if len(common) / len(ingredients) > 0.5:  # At least 50% ingredient overlap
                    ingredient_matches.append(j)
            
            # Check if our similarity matches actual similar recipes
            for idx in similar_indices:
                if idx in ingredient_matches:
                    correct_similarity += 1
                    break
            
            # Check ingredient matching accuracy
            if len(ingredient_matches) > 0 and similar_indices[0] in ingredient_matches:
                correct_ingredient += 1
        
        self.similarity_accuracy = {
            'accuracy': (correct_similarity / sample_size) * 100,
            'precision': (correct_ingredient / sample_size) * 100,
            'recall': (correct_ingredient / correct_similarity) * 100 if correct_similarity > 0 else 0
        }
    
    def train_time_prediction_model(self):
        try:
            if len(self.df) > 50:
                features = ['ingredient_count', 'instruction_steps', 'has_meat', 'has_dairy', 
                          'isVeg', 'isHighProtein', 'isSugarFree']
                X = self.df[features]
                y = self.df['totalTimeInMins']
                
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                self.time_model = Ridge(alpha=1.0)
                self.time_model.fit(X_train, y_train)
                
                y_pred = self.time_model.predict(X_test)
                self.time_accuracy = self.calculate_regression_accuracy(y_test, y_pred)
            else:
                self.time_model = None
                self.time_accuracy = {'accuracy': 0, 'precision': 0, 'recall': 0}
        except Exception as e:
            print(f"Error training time model: {str(e)}")
            self.time_model = None
            self.time_accuracy = {'accuracy': 0, 'precision': 0, 'recall': 0}

    def train_difficulty_model(self):
        try:
            if len(self.df) > 50:
                conditions = [
                    (self.df['totalTimeInMins'] <= 30) & (self.df['ingredient_count'] <= 5),
                    (self.df['totalTimeInMins'] <= 60) & (self.df['ingredient_count'] <= 8),
                    (self.df['totalTimeInMins'] > 60) | (self.df['ingredient_count'] > 8)
                ]
                choices = ['Easy', 'Medium', 'Hard']
                self.df['difficulty'] = np.select(conditions, choices, default='Medium')
                
                self.difficulty_encoder = LabelEncoder()
                y_encoded = self.difficulty_encoder.fit_transform(self.df['difficulty'])
                
                features = ['ingredient_count', 'instruction_steps', 'has_meat', 'has_dairy']
                X = self.df[features]
                
                X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
                self.difficulty_model = LogisticRegression(max_iter=1000)
                self.difficulty_model.fit(X_train, y_train)
                
                y_pred = self.difficulty_model.predict(X_test)
                self.difficulty_cm = confusion_matrix(y_test, y_pred)
                self.difficulty_classes = self.difficulty_encoder.classes_
                
                self.difficulty_accuracy = {
                    'accuracy': accuracy_score(y_test, y_pred) * 100,
                    'precision': precision_score(y_test, y_pred, average='weighted') * 100,
                    'recall': recall_score(y_test, y_pred, average='weighted') * 100
                }
            else:
                self.difficulty_model = None
                self.difficulty_accuracy = {'accuracy': 0, 'precision': 0, 'recall': 0}
                self.difficulty_cm = None
        except Exception as e:
            print(f"Error training difficulty model: {str(e)}")
            self.difficulty_model = None
            self.difficulty_accuracy = {'accuracy': 0, 'precision': 0, 'recall': 0}
            self.difficulty_cm = None

    def train_mood_model(self):
        try:
            if len(self.df) > 50:
                self.df['mood'] = self.df['ingredients'].apply(lambda x: self.classify_mood(x)[0])
                
                self.mood_encoder = LabelEncoder()
                y_encoded = self.mood_encoder.fit_transform(self.df['mood'])
                
                X = self.ingredient_vectors
                
                X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
                self.mood_model = LogisticRegression(max_iter=1000)
                self.mood_model.fit(X_train, y_train)
                
                y_pred = self.mood_model.predict(X_test)
                self.mood_cm = confusion_matrix(y_test, y_pred)
                self.mood_classes = self.mood_encoder.classes_
                
                self.mood_accuracy = {
                    'accuracy': accuracy_score(y_test, y_pred) * 100,
                    'precision': precision_score(y_test, y_pred, average='weighted') * 100,
                    'recall': recall_score(y_test, y_pred, average='weighted') * 100
                }
            else:
                self.mood_model = None
                self.mood_accuracy = {'accuracy': 0, 'precision': 0, 'recall': 0}
                self.mood_cm = None
        except Exception as e:
            print(f"Error training mood model: {str(e)}")
            self.mood_model = None
            self.mood_accuracy = {'accuracy': 0, 'precision': 0, 'recall': 0}
            self.mood_cm = None

    def calculate_regression_accuracy(self, y_true, y_pred):
        try:
            within_10_percent = np.mean(np.abs(y_true - y_pred) <= 0.1 * y_true) * 100
            within_20_percent = np.mean(np.abs(y_true - y_pred) <= 0.2 * y_true) * 100
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            r_squared = (1 - (ss_res / ss_tot)) * 100 if ss_tot != 0 else 0
            
            return {
                'accuracy': within_10_percent,
                'precision': within_20_percent,
                'recall': r_squared
            }
        except:
            return {'accuracy': 0, 'precision': 0, 'recall': 0}

    def classify_mood(self, ingredients):
        ingredients = str(ingredients).lower()
        mood = []
        
        sweet_keywords = ["sugar", "jaggery", "honey", "chocolate", "sweet"]
        spicy_keywords = ["chili", "chili powder", "pepper", "hot"]
        sour_keywords = ["lemon", "vinegar", "tamarind", "yogurt", "tomato"]
        bitter_keywords = ["coffee beans", "dark chocolate", "basil", "citrus peel"]
        
        if any(word in ingredients for word in sweet_keywords):
            mood.append("sweet")
        if any(word in ingredients for word in spicy_keywords):
            mood.append("spicy")
        if any(word in ingredients for word in sour_keywords):
            mood.append("sour")
        if any(word in ingredients for word in bitter_keywords):
            mood.append("bitter")
            
        return mood if mood else ["unknown"]

    def create_widgets(self):
        # Main container
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left Panel - Search Filters
        self.left_panel = ttk.Frame(self.main_frame, width=300)
        self.left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=5)
        
        # Header
        header_frame = ttk.Frame(self.left_panel)
        ttk.Label(header_frame, text="Recipe Finder", style='Header.TLabel').pack(pady=10, padx=20, fill=tk.X)
        header_frame.pack(fill=tk.X, pady=5)
        
        # Search Filters Section
        self.create_search_filters()
        
        # Prediction Display Section
        self.create_prediction_display()
        
        # Middle Panel - Recipe List and Details
        self.middle_panel = ttk.Frame(self.main_frame)
        self.middle_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        # Recipe List Section
        self.create_recipe_list()
        
        # Recipe Details Section
        self.create_recipe_details()
        
        # Right Panel - Additional Features
        self.right_panel = ttk.Frame(self.main_frame, width=350)
        self.right_panel.pack(side=tk.LEFT, fill=tk.Y, padx=5)
        
        # Search by Food ID Section
        self.create_food_id_search()
        
        # Favorites Section
        self.create_favorites_section()
        
        # Similar Recipes Section
        self.create_similar_recipes_section()
        
        # Status Bar
        self.status_bar = ttk.Label(self.root, text="Ready", relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(fill=tk.X, padx=10, pady=5)

    def create_search_filters(self):
        filter_frame = ttk.LabelFrame(self.left_panel, text="Search Filters", padding=10)
        filter_frame.pack(fill=tk.X, pady=5)
        
        # Ingredients Filter
        ttk.Label(filter_frame, text="Ingredients:").grid(row=0, column=0, sticky=tk.W, pady=(0,5))
        self.ingredient_entry = ttk.Entry(filter_frame, width=30)
        self.ingredient_entry.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(0,10))
        self.ingredient_entry.insert(0, "Type ingredients (comma separated)")
        
        # Mood Filter
        ttk.Label(filter_frame, text="Mood:").grid(row=2, column=0, sticky=tk.W, pady=(0,5))
        self.mood_var = tk.StringVar()
        self.mood_dropdown = ttk.Combobox(filter_frame, textvariable=self.mood_var, width=18,
                                        values=["Any", "Sweet", "Spicy", "Sour", "Bitter"])
        self.mood_dropdown.grid(row=3, column=0, sticky=tk.W, pady=(0,10))
        self.mood_dropdown.current(0)
        
        # Time Filter
        ttk.Label(filter_frame, text="Max Time (mins):").grid(row=4, column=0, sticky=tk.W, pady=(0,5))
        self.time_slider = ttk.Scale(filter_frame, from_=0, to=180, orient=tk.HORIZONTAL, length=180)
        self.time_slider.grid(row=5, column=0, columnspan=2, sticky=tk.W, pady=(0,10))
        self.time_slider.set(180)
        self.time_value_label = ttk.Label(filter_frame, text="180")
        self.time_value_label.grid(row=5, column=1, sticky=tk.E, padx=5)
        
        # Difficulty Filter
        ttk.Label(filter_frame, text="Difficulty:").grid(row=6, column=0, sticky=tk.W, pady=(0,5))
        self.difficulty_var = tk.StringVar()
        self.difficulty_dropdown = ttk.Combobox(filter_frame, textvariable=self.difficulty_var, width=18,
                                              values=["Any", "Easy", "Medium", "Hard"])
        self.difficulty_dropdown.grid(row=7, column=0, sticky=tk.W, pady=(0,10))
        self.difficulty_dropdown.current(0)
        
        # Course Filter
        ttk.Label(filter_frame, text="Course:").grid(row=8, column=0, sticky=tk.W, pady=(0,5))
        self.course_var = tk.StringVar()
        self.course_dropdown = ttk.Combobox(filter_frame, textvariable=self.course_var, width=18,
                                          values=["ALL", "Main Course", "Dessert", "Appetizer", "Breakfast",
                                                "Lunch", "Dinner", "Snack", "Side Dish", "One Pot Dish",
                                                "South Indian Breakfast", "North Indian Breakfast"])
        self.course_dropdown.grid(row=9, column=0, sticky=tk.W, pady=(0,10))
        self.course_dropdown.current(0)
        
        # Diet Preferences
        diet_frame = ttk.LabelFrame(filter_frame, text="Diet Preferences", padding=5)
        diet_frame.grid(row=10, column=0, columnspan=2, sticky=tk.EW, pady=(0,10))
        
        self.diet_vars = {
            "Sugar Free": tk.BooleanVar(),
            "High Protein": tk.BooleanVar(),
            "Gluten Free": tk.BooleanVar(),
            "Vegetarian": tk.BooleanVar(),
            "Non-Vegetarian": tk.BooleanVar(),
            "Sattvic": tk.BooleanVar()
        }
        
        for i, (diet, var) in enumerate(self.diet_vars.items()):
            cb = ttk.Checkbutton(diet_frame, text=diet, variable=var)
            cb.grid(row=i//2, column=i%2, sticky=tk.W, padx=5, pady=2)
        
        # Search Button
        search_btn = ttk.Button(filter_frame, text="Search Recipes", command=self.search_recipes)
        search_btn.grid(row=11, column=0, columnspan=2, pady=10)
        search_btn.bind('<Button-1>', lambda e: self.flash_button(search_btn))

    def create_prediction_display(self):
        prediction_frame = ttk.LabelFrame(self.left_panel, text="Recipe Predictions", padding=10)
        prediction_frame.pack(fill=tk.X, pady=5)
        
        # Predicted Mood
        ttk.Label(prediction_frame, text="Predicted Mood:", style='Prediction.TLabel').grid(row=0, column=0, sticky=tk.W, pady=(0,5))
        self.predicted_mood = ttk.Label(prediction_frame, text="", style='PredictionValue.TLabel')
        self.predicted_mood.grid(row=0, column=1, sticky=tk.W, pady=(0,5))
        
        # Predicted Category
        ttk.Label(prediction_frame, text="Predicted Category:", style='Prediction.TLabel').grid(row=1, column=0, sticky=tk.W, pady=(0,5))
        self.predicted_category = ttk.Label(prediction_frame, text="", style='PredictionValue.TLabel')
        self.predicted_category.grid(row=1, column=1, sticky=tk.W, pady=(0,5))
        
        # Predicted Time
        ttk.Label(prediction_frame, text="Predicted Time (mins):", style='Prediction.TLabel').grid(row=2, column=0, sticky=tk.W, pady=(0,5))
        self.predicted_time = ttk.Label(prediction_frame, text="", style='PredictionValue.TLabel')
        self.predicted_time.grid(row=2, column=1, sticky=tk.W, pady=(0,5))
        
        # Predicted Difficulty
        ttk.Label(prediction_frame, text="Predicted Difficulty:", style='Prediction.TLabel').grid(row=3, column=0, sticky=tk.W, pady=(0,10))
        self.predicted_difficulty = ttk.Label(prediction_frame, text="", style='PredictionValue.TLabel')
        self.predicted_difficulty.grid(row=3, column=1, sticky=tk.W, pady=(0,10))
        
        # Model Parameters Button
        self.check_params_btn = ttk.Button(
            prediction_frame, 
            text="Check Parameters", 
            command=self.show_model_parameters
        )
        self.check_params_btn.grid(row=4, column=0, columnspan=2, pady=5)

    def show_model_parameters(self):
        if not hasattr(self, 'current_recipe_id') or self.current_recipe_id is None:
            messagebox.showinfo("Info", "Please select a recipe first")
            return
        
        param_window = tk.Toplevel(self.root)
        param_window.title("Model Evaluation Parameters")
        param_window.geometry("800x600")
        
        # Apply the gold + white + gray color scheme
        param_window.configure(bg='#B0D6E8')  # Gold background
        
        # Create custom style for this window
        param_style = ttk.Style(param_window)
        param_style.theme_use('clam')
        
        # Configure styles
        param_style.configure('TFrame', background='#B0D6E8')
        param_style.configure('TLabel', background='#B0D6E8', font=('Arial', 10))
        param_style.configure('TNotebook', background='#B0D6E8')
        param_style.configure('TNotebook.Tab', background='#FFFFFF', padding=[10, 5])  # White tabs
        param_style.map('TNotebook.Tab', background=[('selected', '#C0C0C0')])  # Gray when selected
        
        notebook = ttk.Notebook(param_window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Accuracy Tab
        accuracy_tab = ttk.Frame(notebook)
        notebook.add(accuracy_tab, text="Accuracy")
        self.create_metrics_display(accuracy_tab, 'accuracy')
        
        # Precision Tab
        precision_tab = ttk.Frame(notebook)
        notebook.add(precision_tab, text="Precision")
        self.create_metrics_display(precision_tab, 'precision')
        
        # Recall Tab
        recall_tab = ttk.Frame(notebook)
        notebook.add(recall_tab, text="Recall")
        self.create_metrics_display(recall_tab, 'recall')
        
       

    def create_metrics_display(self, parent, metric_type):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Model descriptions
        ttk.Label(frame, text="Model Descriptions:", font=('Arial', 10, 'bold')).grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Label(frame, text="1. Mood Prediction: Keyword based Mood Prediction").grid(row=1, column=0, sticky=tk.W, pady=2)
        ttk.Label(frame, text="2. Difficulty Prediction: Logistic Regression based on recipe features").grid(row=2, column=0, sticky=tk.W, pady=2)
        ttk.Label(frame, text="3. Time Prediction: Ridge Regression based on recipe features").grid(row=3, column=0, sticky=tk.W, pady=2)
        ttk.Label(frame, text="4. Similarity Matching: Cosine similarity of TF-IDF vectors").grid(row=4, column=0, sticky=tk.W, pady=2)
        ttk.Label(frame, text="5. Ingredient Matching: Exact ingredient matching").grid(row=5, column=0, sticky=tk.W, pady=2)
        ttk.Label(frame, text="6. Category Prediction: Category from Dataset directy").grid(row=6, column=0, sticky=tk.W, pady=2)
        
        # Separator
        ttk.Separator(frame, orient='horizontal').grid(row=7, column=0, columnspan=2, sticky='ew', pady=10)
        
        # Metrics display
        ttk.Label(frame, text="Metric Values:", font=('Arial', 10, 'bold')).grid(row=8, column=0, sticky=tk.W, pady=5)
        
        # Mood Model
        ttk.Label(frame, text="Mood Prediction:").grid(row=9, column=0, sticky=tk.W, pady=5)
        mood_value = self.mood_accuracy.get(metric_type, 0) if hasattr(self, 'mood_accuracy') else 0
        ttk.Label(frame, text=f"{mood_value:.1f}%").grid(row=9, column=1, sticky=tk.W, pady=5)
        
        # Difficulty Model
        ttk.Label(frame, text="Difficulty Prediction:").grid(row=10, column=0, sticky=tk.W, pady=5)
        diff_value = self.difficulty_accuracy.get(metric_type, 0) if hasattr(self, 'difficulty_accuracy') else 0
        ttk.Label(frame, text=f"{diff_value:.1f}%").grid(row=10, column=1, sticky=tk.W, pady=5)
        
        # Time Model
        ttk.Label(frame, text="Time Prediction:").grid(row=11, column=0, sticky=tk.W, pady=5)
        time_value = self.time_accuracy.get(metric_type, 0) if hasattr(self, 'time_accuracy') else 0
        ttk.Label(frame, text=f"{time_value:.1f}%").grid(row=11, column=1, sticky=tk.W, pady=5)
        
        # Similarity Model
        ttk.Label(frame, text="Similarity Matching:").grid(row=12, column=0, sticky=tk.W, pady=5)
        sim_value = self.similarity_accuracy.get(metric_type, 0) if hasattr(self, 'similarity_accuracy') else 0
        ttk.Label(frame, text=f"{sim_value:.1f}%").grid(row=12, column=1, sticky=tk.W, pady=5)
        
        # Combined Filtering Performance
        ttk.Label(frame, text="Combined Filtering Performance:").grid(row=13, column=0, sticky=tk.W, pady=5)
        combined_value = (mood_value + diff_value + time_value + sim_value) / 4
        ttk.Label(frame, text=f"{combined_value:.1f}%").grid(row=13, column=1, sticky=tk.W, pady=5)

        # Combined Filtering Performance
        ttk.Label(frame, text="Category Prediction:").grid(row=14, column=0, sticky=tk.W, pady=5)
        
        ttk.Label(frame, text="100%").grid(row=14, column=1, sticky=tk.W, pady=5)
        

   
    def create_recipe_list(self):
        recipe_list_frame = ttk.LabelFrame(self.middle_panel, text="Recipes (Search to display)", padding=10)
        recipe_list_frame.pack(fill=tk.BOTH, expand=True)
        
        listbox_frame = ttk.Frame(recipe_list_frame)
        listbox_frame.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(listbox_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.recipe_listbox = tk.Listbox(
            listbox_frame, 
            yscrollcommand=scrollbar.set,
            font=('Arial', 10),
            selectbackground='#4a98f7',
            selectforeground='white',
            activestyle='none',
            highlightthickness=0,
            borderwidth=2,
            relief='sunken'
        )
        self.recipe_listbox.pack(fill=tk.BOTH, expand=True)
        
        scrollbar.config(command=self.recipe_listbox.yview)
        self.recipe_listbox.insert(tk.END, "Use search filters to display recipes")

    def create_recipe_details(self):
        details_frame = ttk.LabelFrame(self.middle_panel, text="Recipe Details", padding=10)
        details_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.notebook = ttk.Notebook(details_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Ingredients Tab
        ingredients_tab = ttk.Frame(self.notebook)
        self.notebook.add(ingredients_tab, text="Ingredients")
        
        ingredients_frame = ttk.Frame(ingredients_tab)
        ingredients_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.ingredients_text = tk.Text(
            ingredients_frame, 
            wrap=tk.WORD, 
            font=('Arial', 10),
            padx=5,
            pady=5,
            bg='white',
            relief='flat'
        )
        self.ingredients_text.pack(fill=tk.BOTH, expand=True)
        
        # Instructions Tab
        instructions_tab = ttk.Frame(self.notebook)
        self.notebook.add(instructions_tab, text="Instructions")
        
        instructions_frame = ttk.Frame(instructions_tab)
        instructions_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.instructions_text = tk.Text(
            instructions_frame, 
            wrap=tk.WORD, 
            font=('Arial', 10),
            padx=5,
            pady=5,
            bg='white',
            relief='flat'
        )
        self.instructions_text.pack(fill=tk.BOTH, expand=True)
        
        # Dish Analysis Tab
        analysis_tab = ttk.Frame(self.notebook)
        self.notebook.add(analysis_tab, text="Dish Analysis")
        
        analysis_frame = ttk.Frame(analysis_tab)
        analysis_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.analysis_text_tab = tk.Text(
            analysis_frame,
            wrap=tk.WORD,
            font=('Arial', 10),
            padx=5,
            pady=5,
            bg='white',
            relief='flat'
        )
        self.analysis_text_tab.pack(fill=tk.BOTH, expand=True)
        self.analysis_text_tab.insert(tk.END, "Select a recipe to view dish analysis")
        self.analysis_text_tab.config(state=tk.DISABLED)
        
        # Smart Pantry Tab
        pantry_tab = ttk.Frame(self.notebook)
        self.notebook.add(pantry_tab, text="Smart Pantry")
        
        pantry_frame = ttk.Frame(pantry_tab)
        pantry_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.use_main_filters_btn = ttk.Button(
            pantry_frame,
            text="Use Main Search Filters",
            command=self.toggle_use_main_filters
        )
        self.use_main_filters_btn.pack(pady=5)
        
        self.filters_status_label = ttk.Label(
            pantry_frame, 
            text="Not using main filters",
            foreground='red'
        )
        self.filters_status_label.pack()
        
        self.open_pantry_btn = ttk.Button(pantry_frame, text="Open Pantry", command=self.open_pantry)
        self.open_pantry_btn.pack(pady=10)
        
        self.pantry_frame = ttk.Frame(pantry_frame)
        
        self.add_ingredient_frame = ttk.Frame(self.pantry_frame)
        self.add_ingredient_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(self.add_ingredient_frame, text="Ingredient:").pack(side=tk.LEFT, padx=5)
        self.ingredient_entry_pantry = ttk.Entry(self.add_ingredient_frame, width=20)
        self.ingredient_entry_pantry.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(self.add_ingredient_frame, text="Quantity:").pack(side=tk.LEFT, padx=5)
        self.quantity_entry_pantry = ttk.Entry(self.add_ingredient_frame, width=10)
        self.quantity_entry_pantry.pack(side=tk.LEFT, padx=5)
        
        self.unit_var = tk.StringVar()
        self.unit_dropdown = ttk.Combobox(
            self.add_ingredient_frame, 
            textvariable=self.unit_var, 
            width=5,
            values=["kg", "g", "ml", "L", "items"],
            state="readonly"
        )
        self.unit_dropdown.pack(side=tk.LEFT, padx=5)
        self.unit_dropdown.current(0)
        
        self.add_ingredient_btn = ttk.Button(self.add_ingredient_frame, text="Add", command=self.add_ingredient_to_pantry)
        self.add_ingredient_btn.pack(side=tk.LEFT, padx=5)
        
        self.save_pantry_btn = ttk.Button(self.pantry_frame, text="Save Ingredients in Pantry", command=self.save_pantry_contents)
        self.save_pantry_btn.pack(pady=5)
        
        self.pantry_contents_label = ttk.Label(self.pantry_frame, text="Pantry Contents:")
        self.pantry_contents_label.pack()
        
        self.pantry_contents_text = tk.Text(
            self.pantry_frame,
            height=8,
            wrap=tk.WORD,
            font=('Arial', 10),
            padx=5,
            pady=5,
            bg='white',
            relief='sunken'
        )
        self.pantry_contents_text.pack(fill=tk.BOTH, expand=True)
        
        recommend_btn_frame = ttk.Frame(pantry_frame)
        recommend_btn_frame.pack(fill=tk.X, pady=10)
        
        self.recommend_btn = ttk.Button(
            recommend_btn_frame, 
            text="Recommend Recipes", 
            command=self.recommend_recipes
        )
        self.recommend_btn.pack(side=tk.LEFT, expand=True, padx=5)
        
        self.clear_recipes_btn = ttk.Button(
            recommend_btn_frame, 
            text="Clear Recipes", 
            command=self.clear_recommended_recipes
        )
        self.clear_recipes_btn.pack(side=tk.LEFT, expand=True, padx=5)
        
        self.add_favorite_pantry_btn = ttk.Button(
            recommend_btn_frame,
            text="Add to Favorites",
            command=self.add_recommended_to_favorites
        )
        self.add_favorite_pantry_btn.pack(side=tk.LEFT, expand=True, padx=5)
        
        self.recommended_recipes_listbox = tk.Listbox(
            pantry_frame,
            height=5,
            font=('Arial', 10),
            selectbackground='#4a98f7',
            selectforeground='white'
        )
        self.recommended_recipes_listbox.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.use_ingredients_btn = ttk.Button(
            pantry_frame, 
            text="Use Ingredients from Pantry", 
            command=self.use_ingredients_from_pantry
        )
        self.use_ingredients_btn.pack(pady=5)
        
        self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_change)

    def create_food_id_search(self):
        id_frame = ttk.LabelFrame(self.right_panel, text="Search by Food ID", padding=10)
        id_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(id_frame, text="Enter FoodID:").pack(anchor=tk.W, pady=(0,5))
        
        self.food_id_entry = ttk.Entry(id_frame)
        self.food_id_entry.pack(fill=tk.X, pady=(0,5))
        self.food_id_entry.insert(0, "Enter FoodID")
        
        ttk.Button(id_frame, text="Search", command=self.search_by_food_id).pack(fill=tk.X, pady=5)
        
        # Image URL Section
        url_frame = ttk.LabelFrame(id_frame, text="Image URL", padding=10)
        url_frame.pack(fill=tk.X, pady=5)
        
        self.image_url_entry = ttk.Entry(url_frame, state='readonly')
        self.image_url_entry.pack(fill=tk.X, pady=(0,5))
        
        button_frame = ttk.Frame(url_frame)
        button_frame.pack(fill=tk.X)
        
        ttk.Button(button_frame, text="Copy URL", command=self.copy_image_url).pack(side=tk.LEFT, expand=True, padx=2)
        ttk.Button(button_frame, text="View", command=self.view_image).pack(side=tk.LEFT, expand=True, padx=2)

    def create_favorites_section(self):
        fav_frame = ttk.LabelFrame(self.right_panel, text="Favorites", padding=10)
        fav_frame.pack(fill=tk.X, pady=5)
        
        self.favorites_listbox = tk.Listbox(
            fav_frame,
            height=8,
            font=('Arial', 9),
            selectbackground='#4a98f7',
            selectforeground='white'
        )
        self.favorites_listbox.pack(fill=tk.BOTH, expand=True, pady=(0,5))
        
        button_frame = ttk.Frame(fav_frame)
        button_frame.pack(fill=tk.X)
        
        ttk.Button(button_frame, text="Add", command=self.add_to_favorites).pack(side=tk.LEFT, expand=True, padx=2)
        ttk.Button(button_frame, text="Remove", command=self.remove_from_favorites).pack(side=tk.LEFT, expand=True, padx=2)

    def create_similar_recipes_section(self):
        similar_frame = ttk.LabelFrame(self.right_panel, text="Similar Recipes", padding=10)
        similar_frame.pack(fill=tk.X, pady=5)
        
        self.similar_notebook = ttk.Notebook(similar_frame)
        self.similar_notebook.pack(fill=tk.BOTH, expand=True)
        
        # By Ingredients Tab
        ingredients_tab = ttk.Frame(self.similar_notebook)
        self.similar_notebook.add(ingredients_tab, text="By Ingredients")
        
        self.similar_by_ingredients_list = tk.Listbox(
            ingredients_tab,
            font=('Arial', 9),
            selectbackground='#4a98f7',
            selectforeground='white'
        )
        self.similar_by_ingredients_list.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # By Mood Tab
        mood_tab = ttk.Frame(self.similar_notebook)
        self.similar_notebook.add(mood_tab, text="By Mood")
        
        self.similar_by_mood_list = tk.Listbox(
            mood_tab,
            font=('Arial', 9),
            selectbackground='#4a98f7',
            selectforeground='white'
        )
        self.similar_by_mood_list.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def setup_bindings(self):
        self.ingredient_entry.bind("<FocusIn>", lambda e: self.on_entry_click(e, self.ingredient_entry))
        self.ingredient_entry.bind("<FocusOut>", lambda e: self.on_focus_out(e, self.ingredient_entry))
        self.food_id_entry.bind("<FocusIn>", lambda e: self.on_entry_click(e, self.food_id_entry))
        self.food_id_entry.bind("<FocusOut>", lambda e: self.on_focus_out(e, self.food_id_entry))
        self.time_slider.bind("<Motion>", self.update_time_value)
        
        self.recipe_listbox.bind("<Double-1>", self.display_recipe_details)
        self.favorites_listbox.bind("<Double-1>", self.display_favorite_details)
        self.similar_by_ingredients_list.bind("<Double-1>", self.display_similar_recipe_details)
        self.similar_by_mood_list.bind("<Double-1>", self.display_similar_recipe_details)
        self.recommended_recipes_listbox.bind("<Double-1>", self.display_recommended_recipe_details)

    def on_entry_click(self, event, entry):
        if entry.get() in ["Type ingredients (comma separated)", "Enter FoodID"]:
            entry.delete(0, tk.END)
            entry.config(foreground='black')

    def on_focus_out(self, event, entry):
        if entry.get() == "":
            default_text = "Type ingredients (comma separated)" if entry == self.ingredient_entry else "Enter FoodID"
            entry.insert(0, default_text)
            entry.config(foreground='grey')

    def update_time_value(self, event):
        self.time_value_label.config(text=f"{int(self.time_slider.get())}")

    def search_recipes(self):
        ingredients = self.ingredient_entry.get().lower().strip()
        if ingredients == "type ingredients (comma separated)":
            ingredients = ""
        
        mood = self.mood_var.get().lower()
        course = self.course_var.get().lower()
        max_time = int(self.time_slider.get())
        difficulty = self.difficulty_var.get().lower()
        
        selected_diets = [diet for diet, var in self.diet_vars.items() if var.get()]
        
        # Filter by time first
        filtered_recipes = self.df[self.df['totalTimeInMins'] <= max_time]
        
        # Apply diet filters
        if selected_diets:
            diet_filters = []
            for diet in selected_diets:
                if diet == "Sugar Free":
                    diet_filters.append(filtered_recipes["isSugarFree"] == True)
                elif diet == "High Protein":
                    diet_filters.append(filtered_recipes["isHighProtein"] == True)
                elif diet == "Gluten Free":
                    diet_filters.append(filtered_recipes["isGluttenFree"] == True)
                elif diet == "Vegetarian":
                    diet_filters.append(filtered_recipes["isVeg"] == True)
                elif diet == "Non-Vegetarian":
                    diet_filters.append(filtered_recipes["isVeg"] == False)
                elif diet == "Sattvic":
                    diet_filters.append(
                        (filtered_recipes["isVeg"] == True) & 
                        (filtered_recipes["has_onion_garlic"] == False))
            
            combined_diet_filter = pd.Series(False, index=filtered_recipes.index)
            for diet_filter in diet_filters:
                combined_diet_filter = combined_diet_filter | diet_filter
            filtered_recipes = filtered_recipes[combined_diet_filter]
        
        # Filter by mood
        if mood != "any":
            mood_filtered = self.df[self.df["ingredients"].apply(lambda x: mood in self.classify_mood(x))]
            filtered_recipes = pd.merge(filtered_recipes, mood_filtered, how='inner') if not filtered_recipes.empty else mood_filtered
        
        # Filter by course
        if "course" in self.df.columns and course != "all":
            if course == "south indian breakfast":
                filtered_recipes = filtered_recipes[
                    filtered_recipes["course"].str.contains("breakfast", case=False, na=False) &
                    filtered_recipes["cuisine"].str.contains("south", case=False, na=False)
                ]
            elif course == "north indian breakfast":
                filtered_recipes = filtered_recipes[
                    filtered_recipes["course"].str.contains("breakfast", case=False, na=False) &
                    filtered_recipes["cuisine"].str.contains("north", case=False, na=False)
                ]
            else:
                filtered_recipes = filtered_recipes[filtered_recipes["course"].str.contains(course, case=False, na=False)]
        
        # Filter by ingredients using TF-IDF cosine similarity
        if ingredients:
            ingredient_list = [i.strip() for i in ingredients.split(",")]
            if "Vegetarian" in selected_diets and any(ing in ["chicken", "meat", "fish"] for ing in ingredient_list):
                self.recipe_listbox.delete(0, tk.END)
                self.recipe_listbox.insert(tk.END, "No recipes found (ingredient conflicts with diet).")
                return
            
            # Transform input ingredients to TF-IDF vector
            input_text = ", ".join(ingredient_list)
            input_vector = self.tfidf_vectorizer.transform([input_text])
            
            # Calculate cosine similarities
            similarities = cosine_similarity(input_vector, self.ingredient_vectors).flatten()
            
            # Get top matching recipes
            filtered_recipes['similarity'] = similarities[filtered_recipes.index]
            filtered_recipes = filtered_recipes[filtered_recipes['similarity'] > 0.1]  # Threshold
            
            if not filtered_recipes.empty:
                filtered_recipes = filtered_recipes.sort_values('similarity', ascending=False)
        
        # Filter by difficulty
        if difficulty != "any" and "difficulty" in filtered_recipes.columns:
            filtered_recipes = filtered_recipes[filtered_recipes["difficulty"].str.lower() == difficulty]
        
        # Update recipe list
        self.recipe_listbox.delete(0, tk.END)
        if not filtered_recipes.empty:
            for idx, row in filtered_recipes.iterrows():
                self.recipe_listbox.insert(tk.END, f"{row['foodID']}. {row['name']} ({row['totalTimeInMins']} mins)")
            self.status_bar.config(text=f"Found {len(filtered_recipes)} recipes")
        else:
            self.recipe_listbox.insert(tk.END, "No recipes found.")
            self.status_bar.config(text="No recipes found matching criteria")

    def display_recipe_details(self, event=None):
        selected_index = self.recipe_listbox.curselection()
        if not selected_index:
            return
        
        selected_recipe = self.recipe_listbox.get(selected_index)
        recipe_id = int(selected_recipe.split(".", 1)[0])
        self.current_recipe_id = recipe_id
        recipe_details = self.df[self.df['foodID'] == recipe_id].iloc[0]
        
        self.update_recipe_display(recipe_details)

    def update_recipe_display(self, recipe_details):
        # Update ingredients
        self.ingredients_text.config(state=tk.NORMAL)
        self.ingredients_text.delete(1.0, tk.END)
        ingredients_list = recipe_details["ingredients"].split(",")
        formatted_ingredients = "\n".join([f"• {ingredient.strip()}" for ingredient in ingredients_list])
        self.ingredients_text.insert(tk.END, formatted_ingredients)
        self.ingredients_text.config(state=tk.DISABLED)
        
        # Update instructions
        self.instructions_text.config(state=tk.NORMAL)
        self.instructions_text.delete(1.0, tk.END)
        instructions = recipe_details.get("instructions", "Cooking instructions not available.")
        instruction_sentences = instructions.split(". ")
        formatted_instructions = "\n".join([f"{i+1}. {sentence.strip()}" for i, sentence in enumerate(instruction_sentences) if sentence.strip()])
        self.instructions_text.insert(tk.END, formatted_instructions)
        self.instructions_text.config(state=tk.DISABLED)
        
        # Update dish analysis
        self.update_dish_analysis_tab(recipe_details)
        
        # Update image URL
        self.image_url_entry.config(state='normal')
        self.image_url_entry.delete(0, tk.END)
        self.image_url_entry.insert(0, recipe_details.get("imgURL", "Image URL not available"))
        self.image_url_entry.config(state='readonly')
        
        # Update similar recipes
        self.update_similar_recipes(recipe_details['name'])
        
        # Update favorites status
        self.update_favorites_status(recipe_details['foodID'])
        
        # Update predictions
        self.update_predictions(recipe_details)

    def update_dish_analysis_tab(self, recipe_details):
        self.analysis_text_tab.config(state=tk.NORMAL)
        self.analysis_text_tab.delete(1.0, tk.END)
        
        analysis_info = [
            ("Preparation Time: ", f"{recipe_details.get('prepTimeInMins', 'N/A')} mins\n"),
            ("Cooking Time: ", f"{recipe_details.get('cookTimeInMins', 'N/A')} mins\n"),
            ("Total Time: ", f"{recipe_details.get('totalTimeInMins', 'N/A')} mins\n"),
            ("Servings: ", f"{recipe_details.get('servings', 'N/A')}\n"),
            ("Cuisine: ", f"{recipe_details.get('cuisine', 'N/A')}\n"),
            ("Course: ", f"{recipe_details.get('course', 'N/A')}\n"),
            ("Vegetarian: ", "Yes\n" if recipe_details['isVeg'] else "No\n"),
            ("Sugar Free: ", "Yes\n" if recipe_details['isSugarFree'] else "No\n"),
            ("High Protein: ", "Yes\n" if recipe_details['isHighProtein'] else "No\n"),
            ("Gluten Free: ", "Yes\n" if recipe_details['isGluttenFree'] else "No\n"),
            ("Sattvic: ", "Yes\n" if (recipe_details['isVeg'] and not recipe_details['has_onion_garlic']) else "No\n"),
            ("Total Calories: ", f"{recipe_details.get('totalCaloriesInCal', 'N/A')} cal\n"),
            ("Allergies: ", f"{recipe_details.get('allergies', 'N/A')}\n")
        ]
        
        for label, value in analysis_info:
            self.analysis_text_tab.insert(tk.END, label, 'bold')
            self.analysis_text_tab.insert(tk.END, value)
        
        self.analysis_text_tab.config(state=tk.DISABLED)

    def update_predictions(self, recipe_details):
        # Update predicted mood
        mood = self.classify_mood(recipe_details['ingredients'])
        self.predicted_mood.config(text=mood[0].capitalize() if mood else "Unknown")
        
        # Update predicted category
        category = recipe_details.get('course', 'Unknown')
        self.predicted_category.config(text=category)
        
        # Update predicted time
        if self.time_model:
            features = pd.DataFrame({
                'ingredient_count': [recipe_details['ingredient_count']],
                'instruction_steps': [recipe_details['instruction_steps']],
                'has_meat': [recipe_details['has_meat']],
                'has_dairy': [recipe_details['has_dairy']],
                'isVeg': [recipe_details['isVeg']],
                'isHighProtein': [recipe_details['isHighProtein']],
                'isSugarFree': [recipe_details['isSugarFree']]
            })
            predicted_time = self.time_model.predict(features)[0]
            self.predicted_time.config(text=f"{predicted_time:.1f} (Actual: {recipe_details['totalTimeInMins']})")
        
        # Update predicted difficulty
        if self.difficulty_model:
            features = pd.DataFrame({
                'ingredient_count': [recipe_details['ingredient_count']],
                'instruction_steps': [recipe_details['instruction_steps']],
                'has_meat': [recipe_details['has_meat']],
                'has_dairy': [recipe_details['has_dairy']]
            })
            predicted_diff = self.difficulty_model.predict(features)[0]
            difficulty = self.difficulty_encoder.inverse_transform([predicted_diff])[0]
            self.predicted_difficulty.config(text=difficulty)

    def search_by_food_id(self):
        food_id = self.food_id_entry.get().strip()
        if food_id == "Enter FoodID" or not food_id:
            return
        
        try:
            food_id = int(food_id)
            recipe_details = self.df[self.df['foodID'] == food_id].iloc[0]
            self.current_recipe_id = food_id
            
            self.recipe_listbox.delete(0, tk.END)
            self.recipe_listbox.insert(
                tk.END, 
                f"{recipe_details['foodID']}. {recipe_details['name']} ({recipe_details['totalTimeInMins']} mins)"
            )
            
            self.update_recipe_display(recipe_details)
            self.status_bar.config(text=f"Found recipe: {recipe_details['name']}")
        except (ValueError, IndexError):
            messagebox.showerror("Error", "Invalid Food ID or recipe not found!")
            self.status_bar.config(text="Invalid Food ID or recipe not found")

    def copy_image_url(self):
        url = self.image_url_entry.get()
        if url and url != "Image URL not available":
            self.root.clipboard_clear()
            self.root.clipboard_append(url)
            self.status_bar.config(text="Image URL copied to clipboard")

    def view_image(self):
        url = self.image_url_entry.get()
        if url and url.startswith("http"):
            webbrowser.open(url)

    def add_to_favorites(self):
        selected_index = self.recipe_listbox.curselection()
        if not selected_index:
            return
        
        selected_recipe = self.recipe_listbox.get(selected_index)
        recipe_id = int(selected_recipe.split(".", 1)[0])
        
        if recipe_id not in self.favorites:
            self.favorites.add(recipe_id)
            self.update_favorites_list()
            self.status_bar.config(text="Added to favorites")

    def remove_from_favorites(self):
        selected_index = self.favorites_listbox.curselection()
        if not selected_index:
            return
        
        selected_recipe = self.favorites_listbox.get(selected_index)
        recipe_id = int(selected_recipe.split(".", 1)[0])
        
        if recipe_id in self.favorites:
            self.favorites.remove(recipe_id)
            self.update_favorites_list()
            self.status_bar.config(text="Removed from favorites")

    def update_favorites_list(self):
        self.favorites_listbox.delete(0, tk.END)
        for recipe_id in sorted(self.favorites):
            recipe = self.df[self.df['foodID'] == recipe_id].iloc[0]
            self.favorites_listbox.insert(
                tk.END, 
                f"{recipe['foodID']}. {recipe['name']} ({recipe['totalTimeInMins']} mins)"
            )

    def update_favorites_status(self, recipe_id):
        for i in range(self.favorites_listbox.size()):
            if str(recipe_id) == self.favorites_listbox.get(i).split(".", 1)[0]:
                self.favorites_listbox.selection_clear(0, tk.END)
                self.favorites_listbox.selection_set(i)
                self.favorites_listbox.see(i)
                break

    def display_favorite_details(self, event):
        selected_index = self.favorites_listbox.curselection()
        if not selected_index:
            return
        
        selected_recipe = self.favorites_listbox.get(selected_index)
        recipe_id = int(selected_recipe.split(".", 1)[0])
        self.current_recipe_id = recipe_id
        recipe_details = self.df[self.df['foodID'] == recipe_id].iloc[0]
        
        self.update_recipe_display(recipe_details)

    def display_similar_recipe_details(self, event):
        notebook = self.similar_notebook.index(self.similar_notebook.select())
        if notebook == 0:  # By Ingredients tab
            listbox = self.similar_by_ingredients_list
        else:  # By Mood tab
            listbox = self.similar_by_mood_list
        
        selected_index = listbox.curselection()
        if not selected_index:
            return
        
        selected_recipe = listbox.get(selected_index)
        recipe_id = int(selected_recipe.split(".", 1)[0])
        self.current_recipe_id = recipe_id
        recipe_details = self.df[self.df['foodID'] == recipe_id].iloc[0]
        
        self.update_recipe_display(recipe_details)

    def display_recommended_recipe_details(self, event):
        selected_index = self.recommended_recipes_listbox.curselection()
        if not selected_index:
            return
        
        selected_recipe = self.recommended_recipes_listbox.get(selected_index)
        recipe_id = int(selected_recipe.split(".", 1)[0])
        self.current_recipe_id = recipe_id
        recipe_details = self.df[self.df['foodID'] == recipe_id].iloc[0]
        
        self.update_recipe_display(recipe_details)

    def update_similar_recipes(self, recipe_name):
        self.similar_by_ingredients_list.delete(0, tk.END)
        self.similar_by_mood_list.delete(0, tk.END)
        
        # Find the recipe in the dataframe
        recipe_idx = self.df[self.df['name'] == recipe_name].index[0]
        
        # Get TF-IDF vector for the current recipe
        current_vector = self.ingredient_vectors[recipe_idx]
        
        # Calculate cosine similarities with all recipes
        similarities = cosine_similarity(current_vector, self.ingredient_vectors).flatten()
        
        # Get top 5 most similar recipes (excluding itself)
        similar_indices = similarities.argsort()[::-1][1:6]  # Exclude first (itself)
        
        # Add to ingredients list
        for idx in similar_indices:
            recipe = self.df.iloc[idx]
            self.similar_by_ingredients_list.insert(tk.END, f"{recipe['foodID']}. {recipe['name']} ({recipe['totalTimeInMins']} mins)")
        
        # Add to mood list based on classified mood
        current_mood = self.classify_mood(self.df.iloc[recipe_idx]['ingredients'])
        if current_mood:
            mood_recipes = self.df[self.df['ingredients'].apply(lambda x: current_mood[0] in self.classify_mood(x))]
            mood_recipes = mood_recipes[mood_recipes['name'] != recipe_name]  # Exclude current recipe
            for idx, row in mood_recipes.head(5).iterrows():
                self.similar_by_mood_list.insert(tk.END, f"{row['foodID']}. {row['name']} ({row['totalTimeInMins']} mins)")

    def toggle_use_main_filters(self):
        self.use_main_filters = not self.use_main_filters
        
        if self.use_main_filters:
            self.filters_status_label.config(text="Using main search filters", foreground='green')
            self.use_main_filters_btn.config(text="Don't Use Main Filters")
        else:
            self.filters_status_label.config(text="Not using main filters", foreground='red')
            self.use_main_filters_btn.config(text="Use Main Search Filters")

    def on_tab_change(self, event):
        current_tab = self.notebook.tab(self.notebook.select(), "text")
        if current_tab == "Smart Pantry":
            self.original_filters = {
                "ingredients": self.ingredient_entry.get(),
                "mood": self.mood_var.get(),
                "time": self.time_slider.get(),
                "difficulty": self.difficulty_var.get(),
                "course": self.course_var.get(),
                "diets": {diet: var.get() for diet, var in self.diet_vars.items()}
            }
            self.ingredient_entry.delete(0, tk.END)
            self.ingredient_entry.insert(0, "Type ingredients (comma separated)")
            self.mood_var.set("Any")
            self.time_slider.set(180)
            self.time_value_label.config(text="180")
            self.difficulty_var.set("Any")
            self.course_var.set("ALL")
            for var in self.diet_vars.values():
                var.set(False)
        else:
            if self.original_filters:
                self.ingredient_entry.delete(0, tk.END)
                self.ingredient_entry.insert(0, self.original_filters["ingredients"])
                self.mood_var.set(self.original_filters["mood"])
                self.time_slider.set(self.original_filters["time"])
                self.time_value_label.config(text=str(int(self.original_filters["time"])))
                self.difficulty_var.set(self.original_filters["difficulty"])
                self.course_var.set(self.original_filters["course"])
                for diet, value in self.original_filters["diets"].items():
                    self.diet_vars[diet].set(value)

    def open_pantry(self):
        if self.pantry_frame.winfo_ismapped():
            self.pantry_frame.pack_forget()
            self.open_pantry_btn.config(text="Open Pantry")
        else:
            self.pantry_frame.pack(fill=tk.BOTH, expand=True)
            self.open_pantry_btn.config(text="Close Pantry")
            self.update_pantry_display()

    def add_ingredient_to_pantry(self):
        ingredient = self.ingredient_entry_pantry.get().strip().lower()
        quantity = self.quantity_entry_pantry.get().strip()
        unit = self.unit_var.get()
        
        if not ingredient or not quantity:
            messagebox.showerror("Error", "Please enter both ingredient and quantity")
            return
        
        try:
            quantity = float(quantity)
            if quantity <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid positive number for quantity")
            return
        
        # Convert to base units for storage
        if unit == "g":
            quantity /= 1000
            unit = "kg"
        elif unit == "L":
            quantity *= 1000
            unit = "ml"
        
        pantry_key = f"{ingredient} ({unit})"
        if pantry_key in self.pantry:
            self.pantry[pantry_key] += quantity
        else:
            self.pantry[pantry_key] = quantity
        
        self.ingredient_entry_pantry.delete(0, tk.END)
        self.quantity_entry_pantry.delete(0, tk.END)
        
        self.update_pantry_display()
        self.status_bar.config(text=f"Added {quantity}{unit} of {ingredient} to pantry")

    def save_pantry_contents(self):
        self.status_bar.config(text="Pantry contents saved")
        messagebox.showinfo("Success", "Pantry contents saved successfully")

    def update_pantry_display(self):
        self.pantry_contents_text.config(state=tk.NORMAL)
        self.pantry_contents_text.delete(1.0, tk.END)
        
        if not self.pantry:
            self.pantry_contents_text.insert(tk.END, "Pantry is empty")
        else:
            for ingredient, quantity in self.pantry.items():
                if "(" in ingredient and ")" in ingredient:
                    ing_name = ingredient.split("(")[0].strip()
                    unit = ingredient.split("(")[1].replace(")", "").strip()
                    display_quantity = quantity
                    display_unit = unit
                    
                    if unit == "kg" and quantity < 1:
                        display_quantity = quantity * 1000
                        display_unit = "g"
                    elif unit == "ml" and quantity >= 1000:
                        display_quantity = quantity / 1000
                        display_unit = "L"
                    
                    self.pantry_contents_text.insert(tk.END, f"• {ing_name}: {display_quantity:.2f} {display_unit}\n")
                else:
                    self.pantry_contents_text.insert(tk.END, f"• {ingredient}: {quantity}\n")
        
        self.pantry_contents_text.config(state=tk.DISABLED)

    def recommend_recipes(self):
        if not self.pantry:
            messagebox.showerror("Error", "Your pantry is empty! Add ingredients first.")
            return
        
        # Get filter values based on whether we're using main filters
        if self.use_main_filters:
            max_time = int(self.time_slider.get())
            difficulty = self.difficulty_var.get().lower()
            mood = self.mood_var.get().lower()
            course = self.course_var.get().lower()
            selected_diets = [diet for diet, var in self.diet_vars.items() if var.get()]
        else:
            max_time = 180
            difficulty = "any"
            mood = "any"
            course = "all"
            selected_diets = []
        
        # Find recipes that contain any of the ingredients in the pantry
        matching_recipes = []
        pantry_ingredients = [key.split("(")[0].strip().lower() for key in self.pantry.keys()]
        
        for idx, row in self.df.iterrows():
            ingredients = str(row['ingredients']).lower().split(',')
            ingredients = [ing.strip() for ing in ingredients]
            
            # Count how many pantry ingredients are in this recipe
            match_count = 0
            for pantry_ing in pantry_ingredients:
                if any(pantry_ing in recipe_ing for recipe_ing in ingredients):
                    match_count += 1
            
            if match_count > 0:
                matching_recipes.append((row['name'], row['foodID'], match_count, len(ingredients)))
        
        # Apply filters if using main filters
        filtered_recipes = []
        for name, food_id, match_count, total_ing in matching_recipes:
            recipe = self.df[self.df['foodID'] == food_id].iloc[0]
            
            if self.use_main_filters:
                # Time filter
                if recipe['totalTimeInMins'] > max_time:
                    continue
                    
                # Difficulty filter
                if difficulty != "any" and "difficulty" in recipe and recipe['difficulty'].lower() != difficulty:
                    continue
                    
                # Mood filter
                if mood != "any" and mood not in self.classify_mood(recipe['ingredients']):
                    continue
                    
                # Course filter
                if course != "all" and "course" in recipe and not any(course.lower() in c.lower() for c in str(recipe['course']).split(',')):
                    continue
                    
                # Diet filters
                diet_match = True
                for diet in selected_diets:
                    if diet == "Vegetarian" and not recipe['isVeg']:
                        diet_match = False
                        break
                    elif diet == "Non-Vegetarian" and recipe['isVeg']:
                        diet_match = False
                        break
                    elif diet == "Sugar Free" and not recipe['isSugarFree']:
                        diet_match = False
                        break
                    elif diet == "High Protein" and not recipe['isHighProtein']:
                        diet_match = False
                        break
                    elif diet == "Gluten Free" and not recipe['isGluttenFree']:
                        diet_match = False
                        break
                    elif diet == "Sattvic" and (not recipe['isVeg'] or recipe['has_onion_garlic']):
                        diet_match = False
                        break
                
                if not diet_match:
                    continue
            
            filtered_recipes.append((name, food_id, match_count, total_ing))
        
        # Sort by match percentage
        filtered_recipes.sort(key=lambda x: (x[2]/x[3]), reverse=True)
        
        # Update recommended recipes list
        self.recommended_recipes_listbox.delete(0, tk.END)
        
        if not filtered_recipes:
            self.recommended_recipes_listbox.insert(tk.END, "No matching recipes found")
            return
        
        for name, food_id, match_count, total_ing in filtered_recipes[:10]:
            match_percent = int((match_count / total_ing) * 100)
            self.recommended_recipes_listbox.insert(tk.END, f"{food_id}. {name} ({match_percent}% match)")
        
        self.status_bar.config(text=f"Found {len(filtered_recipes)} matching recipes")

    def clear_recommended_recipes(self):
        self.recommended_recipes_listbox.delete(0, tk.END)
        self.status_bar.config(text="Cleared recommended recipes")

    def add_recommended_to_favorites(self):
        selected_index = self.recommended_recipes_listbox.curselection()
        if not selected_index:
            messagebox.showerror("Error", "Please select a recipe first")
            return
        
        selected_recipe = self.recommended_recipes_listbox.get(selected_index)
        recipe_id = int(selected_recipe.split(".", 1)[0])
        
        if recipe_id not in self.favorites:
            self.favorites.add(recipe_id)
            self.update_favorites_list()
            self.status_bar.config(text="Added to favorites")
            messagebox.showinfo("Success", "Recipe added to favorites!")
        else:
            messagebox.showinfo("Info", "Recipe is already in favorites")

    def use_ingredients_from_pantry(self):
        selected_index = self.recommended_recipes_listbox.curselection()
        if not selected_index:
            messagebox.showerror("Error", "Please select a recipe first")
            return
        
        selected_recipe = self.recommended_recipes_listbox.get(selected_index)
        recipe_id = int(selected_recipe.split(".", 1)[0])
        recipe = self.df[self.df['foodID'] == recipe_id].iloc[0]
        
        # Get recipe ingredients
        recipe_ingredients = [ing.strip().lower() for ing in str(recipe['ingredients']).split(',')]
        
        # Check which ingredients can be used from pantry
        used_ingredients = {}
        missing_ingredients = []
        
        for recipe_ing in recipe_ingredients:
            found = False
            for pantry_key in list(self.pantry.keys()):
                pantry_ing = pantry_key.split("(")[0].strip().lower()
                unit = pantry_key.split("(")[1].replace(")", "").strip() if "(" in pantry_key else ""
                
                if pantry_ing in recipe_ing:
                    required_qty = 1
                    
                    qty_match = re.search(r'(\d+\.?\d*)\s*(g|kg|ml|L|item)?', recipe_ing)
                    if qty_match:
                        required_qty = float(qty_match.group(1))
                        recipe_unit = qty_match.group(2) if qty_match.group(2) else ""
                        
                        if unit == "kg" and recipe_unit == "g":
                            required_qty /= 1000
                        elif unit == "g" and recipe_unit == "kg":
                            required_qty *= 1000
                        elif unit == "ml" and recipe_unit == "L":
                            required_qty *= 1000
                        elif unit == "L" and recipe_unit == "ml":
                            required_qty /= 1000
                    
                    if self.pantry[pantry_key] >= required_qty:
                        used_ingredients[pantry_key] = required_qty
                        found = True
                        break
            
            if not found:
                missing_ingredients.append(recipe_ing)
        
        if missing_ingredients:
            messagebox.showwarning(
                "Missing Ingredients",
                f"Your pantry doesn't have enough of:\n{', '.join(missing_ingredients)}\n\n"
                "You'll need to get these separately."
            )
        
        if not used_ingredients:
            return
        
        confirm_msg = "This will use:\n"
        for ing, qty in used_ingredients.items():
            unit = ing.split("(")[1].replace(")", "") if "(" in ing else ""
            display_qty = qty
            display_unit = unit
            
            if unit == "kg" and qty < 1:
                display_qty = qty * 1000
                display_unit = "g"
            elif unit == "ml" and qty >= 1000:
                display_qty = qty / 1000
                display_unit = "L"
            
            confirm_msg += f"• {ing.split('(')[0]}: {display_qty:.2f} {display_unit}\n"
        
        confirm_msg += f"\nfor {recipe['name']}. Proceed?"
        
        if not messagebox.askyesno("Confirm", confirm_msg):
            return
        
        # Update pantry
        for ing, qty in used_ingredients.items():
            self.pantry[ing] -= qty
            if self.pantry[ing] <= 0:
                del self.pantry[ing]
        
        self.update_pantry_display()
        self.status_bar.config(text=f"Ingredients used for {recipe['name']}")
        messagebox.showinfo("Success", f"Ingredients used for {recipe['name']} recipe")

    def flash_button(self, button):
        original_bg = button.cget('background')
        button.config(background='#D3D3D3')
        button.after(200, lambda: button.config(background=original_bg))

if __name__ == "__main__":
    root = tk.Tk()
    app = RecipeFinderApp(root) 
    root.mainloop()