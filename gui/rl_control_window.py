import os
import sys
import json
import threading

# Ensure project root is on sys.path when script is executed directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np
from stable_baselines3 import TD3
from simulation.config import load_td3
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from gui.control_window import ControlWindow
from simulation.rl_city import RLCity
from env.accel_traffic_env import AccelTrafficEnv
from simulation.config import PROJECT_ROOT, MODELS_DIR, resolve_model_path
from evaluation.evaluate_all_scenarios import get_scenarios, load_csv_profile

# ==============================================================================
# INTUITIVENESS VERDICT CRITERIA CONFIGURATION
# Named criteria dict evaluating safety, passenger comfort, and string stability
# ==============================================================================
INTUITIVENESS_CRITERIA_CONFIG = {
    'zero_collisions': {
        'title': 'Zero Collisions',
        'desc': 'Total collision steps across all benchmark scenarios must be 0',
        'eval': lambda rl, classical, idm: rl.get('raw', {}).get('collisions', 999) == 0,
        'format_val': lambda rl, overall: f"{rl.get('raw', {}).get('collisions', 0)} collisions",
        'target': '0 collisions',
    },
    'minimum_gap': {
        'title': 'Minimum Gap Safety',
        'desc': 'Worst-case minimum bumper headway margin must be >= 2.00 m',
        'eval': lambda rl, classical, idm: rl.get('raw', {}).get('min_gap', 0.0) >= 2.00,
        'format_val': lambda rl, overall: f"{rl.get('raw', {}).get('min_gap', 0.0):.2f} m",
        'target': '>= 2.00 m',
    },
    'rms_jerk': {
        'title': 'RMS Jerk Comfort',
        'desc': 'Harmonic RMS jerk must meet automotive comfort grade (<= 0.60 m/s³)',
        'eval': lambda rl, classical, idm: rl.get('raw', {}).get('rms_jerk', 99.0) <= 0.60,
        'format_val': lambda rl, overall: f"{rl.get('raw', {}).get('rms_jerk', 0.0):.2f} m/s³",
        'target': '<= 0.60 m/s³',
    },
    'dii_vs_classical': {
        'title': 'DII vs Classical Controllers',
        'desc': 'Overall DII must exceed standard ACC controller baseline',
        'eval': lambda rl, classical, idm: rl.get('DII', 0.0) >= classical.get('ACC', {}).get('DII', 0.0),
        'format_val': lambda rl, overall: f"{rl.get('DII', 0.0):.1f} (vs ACC {overall.get('ACC', {}).get('DII', 0.0):.1f})",
        'target': '>= ACC DII',
    },
    'wave_ratio': {
        'title': 'Wave Ratio Damping',
        'desc': 'Upstream deceleration amplification must not exceed shock threshold (<= 1.25x)',
        'eval': lambda rl, classical, idm: rl.get('raw', {}).get('wave_ratio', 99.0) <= 1.25,
        'format_val': lambda rl, overall: f"{rl.get('raw', {}).get('wave_ratio', 0.0):.2f}x",
        'target': '<= 1.25x',
    },
    'cut_in_resistance': {
        'title': 'Cut-In Resistance (X-Envelope)',
        'desc': 'Peak forward gap must not breach dynamic insertion envelope (max s_front/X <= 1.00x)',
        'eval': lambda rl, classical, idm: rl.get('raw', {}).get('max_x_ratio', rl.get('cut_in', {}).get('max_x_ratio', 0.5)) <= 1.00,
        'format_val': lambda rl, overall: f"{rl.get('raw', {}).get('max_x_ratio', rl.get('cut_in', {}).get('max_x_ratio', 0.0)):.2f}x",
        'target': '<= 1.00x',
    },
}


class RLControlWindow(ControlWindow):
    def __init__(self, master):
        self.model = None
        self.model_loaded = False
        self.active_model_path = ""
        self.current_step = 0
        self.live_tiles = {}
        self.running_intuitiveness_stats = {}
        self._eval_running = False
        super().__init__(master)
        # Load any existing intuitiveness results into Intuitiveness tab
        self._load_intuitiveness_log()

    def _configure_style(self):
        super()._configure_style()
        style = ttk.Style(self.master)

        # Sleek modern notebook tab styles for light theme
        style.configure("TNotebook", background="#f1f5f9", borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#e2e8f0",
            foreground="#475569",
            padding=[16, 8],
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#ffffff"), ("active", "#f1f5f9")],
            foreground=[("selected", "#0284c7"), ("active", "#0f172a")]
        )

        # Treeview styles for intuitiveness table
        style.configure(
            "Intuitiveness.Treeview",
            background="#ffffff",
            foreground="#0f172a",
            fieldbackground="#ffffff",
            rowheight=28,
            font=("Segoe UI", 9),
            borderwidth=0,
        )
        style.configure(
            "Intuitiveness.Treeview.Heading",
            background="#f1f5f9",
            foreground="#0f172a",
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
        )
        style.map(
            "Intuitiveness.Treeview",
            background=[("selected", "#e0f2fe")],
            foreground=[("selected", "#0369a1")]
        )

    def _build_layout(self):
        super()._build_layout()
        # System Ready status bar removed per user request
        self.status_bar_frame = None
        self.status_bar = None

    def _build_controls(self):
        super()._build_controls()

        # Benchmark Scenario Selection Section (inside single unified side panel)
        scenario_section = tk.Frame(self.controls_container, bg="#ffffff")
        scenario_section.pack(fill="x", pady=(0, 16))

        ttk.Label(scenario_section, text="Scenario Selection", style="Section.TLabel").pack(anchor="w", pady=(0, 8))

        self.benchmark_scenarios = get_scenarios()
        self.scenario_options = ["0. Default Free Simulation"] + [sc['name'] for sc in self.benchmark_scenarios]
        self.selected_scenario_var = tk.StringVar(value=self.scenario_options[0])

        self.scenario_combobox = ttk.Combobox(
            scenario_section,
            textvariable=self.selected_scenario_var,
            values=self.scenario_options,
            state="readonly",
            style="TCombobox",
        )
        self.scenario_combobox.pack(fill="x", pady=(0, 6))
        self.scenario_combobox.bind("<<ComboboxSelected>>", self._on_scenario_selected)

        self.scenario_info_label = ttk.Label(
            scenario_section,
            text="Mode: Free simulation using parameter values",
            style="Meta.TLabel",
        )
        self.scenario_info_label.pack(anchor="w")

        # RL Model Selection Section (inside single unified side panel)
        model_section = tk.Frame(self.controls_container, bg="#ffffff")
        model_section.pack(fill="x", pady=(0, 16))

        ttk.Label(model_section, text="RL Model Selection", style="Section.TLabel").pack(anchor="w", pady=(0, 8))

        self.available_models = self._scan_available_models()
        default_choice = list(self.available_models.keys())[0] if self.available_models else ""
        self.selected_model_var = tk.StringVar(value=default_choice)

        selector_row = tk.Frame(model_section, bg="#ffffff")
        selector_row.pack(fill="x", pady=(0, 6))
        selector_row.columnconfigure(0, weight=1)

        self.model_combobox = ttk.Combobox(
            selector_row,
            textvariable=self.selected_model_var,
            values=list(self.available_models.keys()),
            state="readonly",
            style="TCombobox",
        )
        self.model_combobox.grid(row=0, column=0, sticky="ew", padx=(0, 8), pady=2)
        self.model_combobox.bind("<<ComboboxSelected>>", self._on_model_dropdown_changed)

        self.browse_model_button = ttk.Button(
            selector_row,
            text="Browse...",
            command=self._browse_model_file,
            style="TButton",
        )
        self.browse_model_button.grid(row=0, column=1, sticky="e", pady=2)

        self.model_status_label = ttk.Label(
            model_section,
            text="Initializing model...",
            style="Meta.TLabel",
        )
        self.model_status_label.pack(anchor="w")

        # Load initial model
        if default_choice and default_choice in self.available_models:
            self.load_rl_model(self.available_models[default_choice])

        # Promote Scenario Selection, Model Selection, and Simulation Actions to top of side panel
        first_widget = self.control_cards[0] if hasattr(self, 'control_cards') and self.control_cards else None
        action_card = getattr(self, 'action_card', None) or (self.run_button.master if hasattr(self, 'run_button') else None)
        if first_widget:
            scenario_section.pack(fill="x", pady=(0, 16), before=first_widget)
            model_section.pack(fill="x", pady=(0, 16), before=first_widget)
            if action_card:
                action_card.pack(fill="x", pady=(0, 16), before=first_widget)

    def _apply_car_identities(self, city, sc=None):
        """
        Applies human-driven and autonomous algorithmic roles, color tags,
        and attributes across all vehicles in a city for the selected scenario.
        """
        if not city or not getattr(city, 'cars', None):
            return

        from evaluation.evaluate_all_scenarios import HUMAN_PROFILES

        if sc is not None:
            human_lead = sc.get('human_lead', False) or sc.get('reckless_lead', False)
            human_trailing = sc.get('human_trailing', False) or sc.get('reckless_trailing', False)
            human_idx = sc.get('human_car_index', sc.get('braking_car_index', None))
            human_assignments = sc.get('human_assignments', {})

            for i, car in enumerate(city.cars):
                is_human = False
                p_name = None
                if i == 0 and human_lead:
                    is_human = True
                elif i == len(city.cars) - 1 and human_trailing:
                    is_human = True
                elif human_idx is not None and i == human_idx:
                    is_human = True
                elif i in human_assignments:
                    is_human = True
                    p_name = human_assignments[i]

                car.is_human = is_human
                car.is_reckless = is_human
                car.driver_type = 'HUMAN' if is_human else 'ALGORITHM'
                car.human_profile_name = p_name

                if is_human:
                    if p_name and p_name in HUMAN_PROFILES:
                        car.color = HUMAN_PROFILES[p_name]['color']
                        car.original_color = car.color
                        car.human_profile = dict(HUMAN_PROFILES[p_name])
                    else:
                        car.color = "#ef4444"  # Default human driver (vivid crimson red)
                        car.original_color = "#ef4444"
                else:
                    if i == 0:
                        car.color = "#38bdf8"  # Autonomous lead (sky blue)
                        car.original_color = "#38bdf8"
                    elif getattr(car, 'is_rl', False) or (city is getattr(self, 'city_rl', None) and i == 1):
                        car.color = "#22c55e"  # RL ego agent (emerald green)
                        car.original_color = "#22c55e"
                    elif i == len(city.cars) - 1:
                        car.color = "#94a3b8"  # Autonomous trailing follower (slate silver)
                        car.original_color = "#94a3b8"
                    else:
                        car.color = "#3b82f6"  # Platoon follower (blue)
                        car.original_color = "#3b82f6"
        else:
            for i, car in enumerate(city.cars):
                car.is_human = False
                car.is_reckless = False
                car.driver_type = 'ALGORITHM'
                car.human_profile_name = None
                if i == 0:
                    car.color = "#38bdf8"
                    car.original_color = "#38bdf8"
                elif getattr(car, 'is_rl', False) or (city is getattr(self, 'city_rl', None) and i == 1):
                    car.color = "#22c55e"
                    car.original_color = "#22c55e"
                elif i == len(city.cars) - 1:
                    car.color = "#94a3b8"
                    car.original_color = "#94a3b8"
                else:
                    car.color = "#3b82f6"
                    car.original_color = "#3b82f6"

    def _on_scenario_selected(self, _event=None):
        sel_idx = self.scenario_combobox.current()
        if sel_idx > 0 and sel_idx <= len(self.benchmark_scenarios):
            sc = self.benchmark_scenarios[sel_idx - 1]
            dur = sc.get('dur', 40.0)
            v_des = sc.get('v_des', 15.0)
            car_num = sc.get('car_number', 15)
            human_lead = sc.get('human_lead', False) or sc.get('reckless_lead', False)
            human_trailing = sc.get('human_trailing', False) or sc.get('reckless_trailing', False)
            human_idx = sc.get('human_car_index', sc.get('braking_car_index', None))
            mixed = sc.get('mixed_traffic', False)

            human_info = ""
            if mixed:
                human_info = " | 🚗 50% Auto + 50% Diverse Human IDM"
            elif human_lead and human_trailing:
                human_info = " | 👤 Dual Human Drivers (Red [HUMAN])"
            elif human_lead:
                human_info = " | 👤 Human Lead Driver (Red [HUMAN])"
            elif human_trailing:
                human_info = " | 👤 Human Rear Driver (Red [HUMAN])"
            elif human_idx is not None:
                human_info = f" | 👤 Car #{human_idx + 1} Human Driver (Red [HUMAN])"

            self.scenario_info_label.config(
                text=f"Cars: {car_num} | Dur: {dur:.0f}s | Target: {v_des:.1f} m/s{human_info}",
                foreground="#dc2626" if human_info else "#0284c7"
            )
            # Pre-fill v_des and car_number entries
            if 'v_des' in self.entries:
                self.entries['v_des'].delete(0, tk.END)
                self.entries['v_des'].insert(0, str(v_des))
            if 'car_number' in self.entries:
                self.entries['car_number'].delete(0, tk.END)
                self.entries['car_number'].insert(0, str(car_num))

            # Re-initialize cities with scenario's car_number so canvas immediately reflects car count
            args = []
            param_keys = ["car_number", "kd", "kv", "kc", "v_des", "max_v", "min_v", "min_dis", "reaction_time", "headway_time", "max_a", "min_a", "min_gap", "dt"]
            for key in param_keys:
                val = self.entries[key].get()
                try:
                    val = float(val) if '.' in val or 'e' in val.lower() else int(val)
                except Exception:
                    val = 0
                args.append(val)
            dt = args[-1]
            init_params = args[:-1]
            sensor_delay = float(self.entries['sensor_delay'].get()) if 'sensor_delay' in self.entries else 0.0
            sensor_noise = float(self.entries['sensor_noise'].get()) if 'sensor_noise' in self.entries else 0.0

            self.city_acc.init(*init_params, dt=dt, model='ACC', sensor_delay=sensor_delay, sensor_noise=sensor_noise)
            self.city_bcc.init(*init_params, dt=dt, model='BCC', sensor_delay=sensor_delay, sensor_noise=sensor_noise)
            self.city_accbcc.init(*init_params, dt=dt, model='ACC+BCC', sensor_delay=sensor_delay, sensor_noise=sensor_noise)
            self.city_rl.init(*init_params, dt=dt, model='ACC', sensor_delay=sensor_delay, sensor_noise=sensor_noise)

            for city in [self.city_acc, self.city_bcc, self.city_accbcc, self.city_rl]:
                self._apply_car_identities(city, sc)

            self.painter_acc.set_elements(self.city_acc.roads, self.city_acc.cars)
            self.painter_bcc.set_elements(self.city_bcc.roads, self.city_bcc.cars)
            self.painter_accbcc.set_elements(self.city_accbcc.roads, self.city_accbcc.cars)
            self.painter_rl.set_elements(self.city_rl.roads, self.city_rl.cars)

            for painter in getattr(self, 'painters', []):
                if painter:
                    painter.repaint()
        else:
            self.scenario_info_label.config(
                text="Mode: Free simulation using parameter values",
                foreground="#94a3b8"
            )
            for city in [self.city_acc, self.city_bcc, self.city_accbcc, self.city_rl]:
                self._apply_car_identities(city, None)
            for painter in getattr(self, 'painters', []):
                if painter:
                    painter.repaint()

    def _scan_available_models(self):
        models = {}
        default_path = resolve_model_path("td3_accel_agent.zip")
        if os.path.exists(default_path):
            models["Default (td3_accel_agent.zip)"] = os.path.abspath(default_path)

        models_dir = str(MODELS_DIR)
        if os.path.exists(models_dir):
            for root, _, files in os.walk(models_dir):
                for f in sorted(files):
                    if f.endswith(".zip") and f != "td3_accel_agent.zip":
                        full_path = os.path.join(root, f)
                        rel_path = os.path.relpath(full_path, start=str(PROJECT_ROOT)).replace("\\", "/")
                        label = f"models/{f}" if root == models_dir else rel_path
                        models[label] = full_path

        return models

    def _on_model_dropdown_changed(self, _event=None):
        choice = self.selected_model_var.get()
        if choice in self.available_models:
            self.load_rl_model(self.available_models[choice])
        elif os.path.exists(choice):
            self.load_rl_model(choice)

    def _browse_model_file(self):
        filename = filedialog.askopenfilename(
            title="Select TD3 Model Checkpoint",
            filetypes=[("Zip Model Files", "*.zip"), ("All Files", "*.*")],
        )
        if filename:
            short_name = os.path.basename(filename)
            self.available_models[short_name] = filename
            self.model_combobox["values"] = list(self.available_models.keys())
            self.selected_model_var.set(short_name)
            self.load_rl_model(filename)

    def load_rl_model(self, model_path):
        if not os.path.isabs(model_path):
            abs_path = os.path.abspath(model_path)
        else:
            abs_path = model_path

        if os.path.exists(abs_path):
            try:
                self.model = load_td3(abs_path)
                self.model_loaded = True
                self.active_model_path = abs_path
                base_name = os.path.basename(abs_path)
                print(f"Successfully loaded RL model from {abs_path}")
                if hasattr(self, "model_status_label"):
                    self.model_status_label.config(
                        text=f"✓ Active: {base_name}",
                        foreground="#4ade80",
                    )
            except Exception as e:
                self.model = None
                self.model_loaded = False
                print(f"Error loading RL model: {e}")
                if hasattr(self, "model_status_label"):
                    self.model_status_label.config(
                        text=f"✗ Error: {e}",
                        foreground="#f87171",
                    )
        else:
            self.model = None
            self.model_loaded = False
            print(f"Warning: RL model '{abs_path}' not found.")
            if hasattr(self, "model_status_label"):
                self.model_status_label.config(
                    text=f"⚠ Not found: {os.path.basename(abs_path)}",
                    foreground="#fbbf24",
                )

    def _build_visualization_area(self):
        self.right_content.columnconfigure(0, weight=1)

        # Top metrics strip removed per user request. Null references maintained for compatibility.
        self.metric_value_total = None
        self.metric_value_vel = None
        self.metric_value_stability = None

        # Create City objects
        self.city_acc = RLCity()
        self.city_bcc = RLCity()
        self.city_accbcc = RLCity()
        self.city_rl = RLCity()

        # Modern Notebook Tabs:
        # Tab 1 = Road Simulation View (with Live Intuitiveness Tiles)
        # Tab 2 = Live Real-Time Telemetry & Gap Profiles
        # Tab 3 = Driver Intuitiveness & Benchmark Evaluation
        self.notebook = ttk.Notebook(self.right_content)
        self.notebook.grid(row=0, column=0, sticky="nsew", pady=(0, 0))
        self.notebook.bind("<<NotebookTabChanged>>", self._on_notebook_tab_changed)

        # Tab 1: Road Simulation View
        self.tab_simulation = ttk.Frame(self.notebook, style="Pane.TFrame")
        self.notebook.add(self.tab_simulation, text="  Road Simulation  ")

        # Fleet Vehicle Color Legend Bar
        legend_frame = tk.Frame(self.tab_simulation, bg="#ffffff", padx=12, pady=8)
        legend_frame.pack(fill="x", pady=(0, 8))

        tk.Label(legend_frame, text="Fleet Legend:", fg="#0f172a", bg="#ffffff", font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 10))
        tk.Label(legend_frame, text="■ Lead (Normal)", fg="#0284c7", bg="#ffffff", font=("Segoe UI", 8, "bold")).pack(side="left", padx=6)
        tk.Label(legend_frame, text="■ RL Ego Agent", fg="#16a34a", bg="#ffffff", font=("Segoe UI", 8, "bold")).pack(side="left", padx=6)
        tk.Label(legend_frame, text="■ Normal Follower", fg="#64748b", bg="#ffffff", font=("Segoe UI", 8, "bold")).pack(side="left", padx=6)
        tk.Label(legend_frame, text="■ Human Car (Whole Sim)", fg="#dc2626", bg="#ffffff", font=("Segoe UI", 8, "bold")).pack(side="left", padx=6)
        tk.Label(legend_frame, text="■ Collision", fg="#ea580c", bg="#ffffff", font=("Segoe UI", 8, "bold")).pack(side="left", padx=6)

        self.visualizations_wrap = ttk.Frame(self.tab_simulation, style="Pane.TFrame")
        self.visualizations_wrap.pack(fill="both", expand=True)

        # Build visualization cards on Tab 1 with live intuitiveness tiles
        self.painter_acc, self.energy_label_acc, self.meta_acc = self._build_visualization_card("ACC", self.city_acc, parent=self.visualizations_wrap, height=140)
        self.painter_bcc, self.energy_label_bcc, self.meta_bcc = self._build_visualization_card("BCC", self.city_bcc, parent=self.visualizations_wrap, height=140)
        self.painter_accbcc, self.energy_label_accbcc, self.meta_accbcc = self._build_visualization_card("ACC+BCC Integration", self.city_accbcc, parent=self.visualizations_wrap, height=140)
        
        rl_title = "RL TD3 Agent (Direct Acceleration)"
        self.painter_rl, self.energy_label_rl, self.meta_rl = self._build_visualization_card(rl_title, self.city_rl, parent=self.visualizations_wrap, height=140)

        self.painters = [self.painter_acc, self.painter_bcc, self.painter_accbcc, self.painter_rl]

        # Tab 2: Live Real-Time Telemetry & Gap Profiles
        self.tab_telemetry = ttk.Frame(self.notebook, style="Pane.TFrame")
        self.notebook.add(self.tab_telemetry, text="  Real-Time Telemetry & Gaps  ")
        self._build_realtime_telemetry_tab()

        # Tab 3: Driver Intuitiveness & Benchmark Suite
        self.tab_intuitiveness = ttk.Frame(self.notebook, style="Pane.TFrame")
        self.notebook.add(self.tab_intuitiveness, text="  Driver Intuitiveness & Benchmark  ")
        self._build_intuitiveness_tab()

    def _build_visualization_card(self, title, city_obj, parent=None, height=140):
        painter, energy_label, meta_label = super()._build_visualization_card(
            title, city_obj, parent=parent, height=height
        )
        card = energy_label.master

        # Identify controller key
        ctrl_key = "ACC"
        if "BCC" in title and "ACC+BCC" not in title and "+" not in title:
            ctrl_key = "BCC"
        elif "ACC+BCC" in title or "Integration" in title or "Combined" in title:
            ctrl_key = "ACC+BCC"
        elif "RL" in title:
            ctrl_key = "RL"

        # Live intuitiveness tiles container strip on Road Simulation card
        tiles_strip = tk.Frame(card, bg="#f8fafc", padx=8, pady=6)
        tiles_strip.pack(fill="x", pady=(8, 0))
        tiles_strip.columnconfigure((0, 1, 2, 3, 4), weight=1)

        tile_defs = [
            ("jerk", "RMS Jerk", 0),
            ("flips", "Sign Flips", 1),
            ("wave", "Wave Ratio", 2),
            ("gap", "Min Gap", 3),
            ("col", "Collisions", 4),
        ]

        if not hasattr(self, 'live_tiles'):
            self.live_tiles = {}
        if not hasattr(self, 'running_intuitiveness_stats'):
            self.running_intuitiveness_stats = {}

        self.live_tiles[ctrl_key] = {}
        self.running_intuitiveness_stats[ctrl_key] = {
            'min_gap': float('inf'),
            'collisions': 0,
        }

        for key, label_text, col_idx in tile_defs:
            tile_box = tk.Frame(tiles_strip, bg="#f8fafc", padx=4, pady=2)
            tile_box.grid(row=0, column=col_idx, sticky="ew", padx=3)

            tk.Label(
                tile_box,
                text=label_text,
                fg="#64748b",
                bg="#f8fafc",
                font=("Segoe UI", 7, "bold")
            ).pack(anchor="w")

            val_lbl = tk.Label(
                tile_box,
                text="--",
                fg="#0284c7",
                bg="#f8fafc",
                font=("Consolas", 9, "bold")
            )
            val_lbl.pack(anchor="w")
            self.live_tiles[ctrl_key][key] = val_lbl

        return painter, energy_label, meta_label

    def _build_realtime_telemetry_tab(self):
        telemetry_header = tk.Frame(self.tab_telemetry, bg="#ffffff", padx=12, pady=10)
        telemetry_header.pack(fill="x", pady=(0, 6))
        
        title_box = tk.Frame(telemetry_header, bg="#ffffff")
        title_box.pack(side="left")
        
        tk.Label(
            title_box, 
            text="Live Real-Time Telemetry Stream", 
            fg="#0f172a", 
            bg="#ffffff", 
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w")
        
        tk.Label(
            title_box, 
            text="Real-time rendering of Velocity, Acceleration & Inter-Vehicle Gaps across all 4 controllers", 
            fg="#64748b", 
            bg="#ffffff", 
            font=("Segoe UI", 8)
        ).pack(anchor="w")

        btn_box = tk.Frame(telemetry_header, bg="#ffffff")
        btn_box.pack(side="right")
        
        self.live_badge = tk.Label(
            btn_box,
            text="LIVE STREAMING",
            fg="#16a34a",
            bg="#f0fdf4",
            font=("Consolas", 9, "bold"),
            padx=8,
            pady=3
        )
        self.live_badge.pack(side="left", padx=(0, 10))

        ttk.Button(
            btn_box,
            text="Pop-out Window",
            command=self.plot_vel_acc_profiles
        ).pack(side="left")

        # Telemetry Matplotlib Figure (4 rows x 3 columns)
        self.telemetry_fig = Figure(figsize=(13.5, 9.8), dpi=95, facecolor="#ffffff")
        self.telemetry_fig.subplots_adjust(
            left=0.06, right=0.98, top=0.95, bottom=0.06, hspace=0.38, wspace=0.22
        )
        self.telemetry_axes = self.telemetry_fig.subplots(4, 3, sharex='col')

        self.telemetry_canvas = FigureCanvasTkAgg(self.telemetry_fig, master=self.tab_telemetry)
        canvas_widget = self.telemetry_canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True)

        self._init_telemetry_artists()

    def _init_telemetry_artists(self):
        models = [
            ("ACC", self.city_acc),
            ("BCC", self.city_bcc),
            ("ACC+BCC Integration", self.city_accbcc),
            ("RL Direct Acceleration", self.city_rl)
        ]
        
        self.telemetry_lines = {}
        min_dis = getattr(self, 'min_dis', 6.0)

        for r, (name, city) in enumerate(models):
            ax_v = self.telemetry_axes[r, 0]
            ax_a = self.telemetry_axes[r, 1]
            ax_g = self.telemetry_axes[r, 2]

            for ax in (ax_v, ax_a, ax_g):
                ax.clear()
                ax.set_facecolor("#f8fafc")
                ax.grid(True, color="#e2e8f0", linestyle="--", linewidth=0.6, alpha=0.8)
                ax.tick_params(colors="#64748b", labelsize=7.5)
                for spine in ax.spines.values():
                    spine.set_color("#e2e8f0")

            ax_v.set_title(f"{name} Velocity", color="#0f172a", fontsize=8.5, fontweight="bold", pad=3)
            ax_v.set_ylabel("Vel (m/s)", color="#475569", fontsize=8)
            ax_v.set_ylim(-1.0, 32.0)

            ax_a.set_title(f"{name} Acceleration", color="#0f172a", fontsize=8.5, fontweight="bold", pad=3)
            ax_a.set_ylabel("Accel (m/s²)", color="#475569", fontsize=8)
            ax_a.set_ylim(-5.5, 3.5)

            ax_g.set_title(f"{name} Inter-Vehicle Gap", color="#0f172a", fontsize=8.5, fontweight="bold", pad=3)
            ax_g.set_ylabel("Gap (m)", color="#475569", fontsize=8)
            ax_g.set_ylim(0.0, 45.0)

            # Dashed safety min_dis line
            ax_g.axhline(y=min_dis, color="#d97706", linestyle=":", linewidth=1.1, alpha=0.85)

            if r == 3:
                ax_v.set_xlabel("Time (s)", color="#475569", fontsize=8)
                ax_a.set_xlabel("Time (s)", color="#475569", fontsize=8)
                ax_g.set_xlabel("Time (s)", color="#475569", fontsize=8)

            lines_v, lines_a, lines_g = [], [], []
            cars = city.cars if city.cars else []
            for idx, car in enumerate(cars):
                if getattr(car, 'is_reckless', False):
                    color = "#dc2626"
                    lw = 1.6
                elif idx == 0:
                    color = "#0284c7"
                    lw = 1.3
                elif getattr(car, 'is_rl', False) or idx == 1:
                    color = "#16a34a"
                    lw = 1.4
                elif idx == len(cars) - 1:
                    color = "#64748b"
                    lw = 1.1
                else:
                    color = "#94a3b8"
                    lw = 0.8
                
                lv, = ax_v.plot([], [], color=color, linewidth=lw)
                la, = ax_a.plot([], [], color=color, linewidth=lw)
                lines_v.append(lv)
                lines_a.append(la)
                
                if idx > 0:
                    lg, = ax_g.plot([], [], color=color, linewidth=lw)
                    lines_g.append(lg)

            self.telemetry_lines[r] = {'vel': lines_v, 'acc': lines_a, 'gap': lines_g}

        self.telemetry_canvas.draw_idle()

    def _update_realtime_telemetry(self):
        if not hasattr(self, 'telemetry_lines') or not self.telemetry_lines:
            return
            
        dt = getattr(self, 'dt', 0.1)
        max_time = 5.0
        max_gap_seen = 35.0
        
        models = [
            (0, self.city_acc),
            (1, self.city_bcc),
            (2, self.city_accbcc),
            (3, self.city_rl)
        ]
        
        for r, city in models:
            lines_dict = self.telemetry_lines.get(r, None)
            if not lines_dict:
                continue
                
            for idx, car in enumerate(city.cars):
                n_v = len(car.vel_history)
                if n_v == 0:
                    continue
                time_axis = [dt * i for i in range(n_v)]
                if time_axis[-1] > max_time:
                    max_time = time_axis[-1]
                    
                if idx < len(lines_dict['vel']):
                    lines_dict['vel'][idx].set_data(time_axis, car.vel_history)
                if idx < len(lines_dict['acc']):
                    lines_dict['acc'][idx].set_data(time_axis, car.acc_history)
                if idx > 0 and (idx - 1) < len(lines_dict['gap']):
                    n_g = len(car.gap_history)
                    if n_g > 0:
                        t_gap = [dt * i for i in range(n_g)]
                        lines_dict['gap'][idx - 1].set_data(t_gap, car.gap_history)
                        cur_max_g = max(car.gap_history)
                        if cur_max_g > max_gap_seen:
                            max_gap_seen = cur_max_g

        xlim_right = max(5.0, max_time + 0.5)
        for ax in self.telemetry_axes.flat:
            ax.set_xlim(0, xlim_right)
            
        if max_gap_seen > 40.0:
            for r in range(4):
                self.telemetry_axes[r, 2].set_ylim(0, max_gap_seen + 5.0)

        self.telemetry_canvas.draw_idle()

    # ==========================================================================
    # TAB 3: DRIVER INTUITIVENESS & BENCHMARK SUITE
    # ==========================================================================
    def _build_intuitiveness_tab(self):
        canvas = tk.Canvas(self.tab_intuitiveness, bg="#f1f5f9", highlightthickness=0, yscrollincrement=1)
        self.intuitiveness_canvas = canvas
        scrollbar = ttk.Scrollbar(self.tab_intuitiveness, orient="vertical", command=canvas.yview)
        scrollbar.bind("<Button-1>", lambda _e: self._cancel_scroll_anim(self.intuitiveness_canvas), add="+")
        scrollable_frame = tk.Frame(canvas, bg="#f1f5f9")

        scrollable_frame.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas_window = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(canvas_window, width=e.width))

        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y", padx=(4, 6), pady=6)

        # 1. Header Card (Model File Name, Date, and Run Evaluation Button)
        header_card = tk.Frame(scrollable_frame, bg="#ffffff", padx=16, pady=14)
        header_card.pack(fill="x", padx=12, pady=(10, 10))

        header_top = tk.Frame(header_card, bg="#ffffff")
        header_top.pack(fill="x")

        title_box = tk.Frame(header_top, bg="#ffffff")
        title_box.pack(side="left", fill="x", expand=True)

        tk.Label(
            title_box,
            text="Driver Intuitiveness Metric Suite & Human Benchmark",
            fg="#0f172a",
            bg="#ffffff",
            font=("Segoe UI", 12, "bold")
        ).pack(anchor="w")

        meta_row = tk.Frame(title_box, bg="#ffffff")
        meta_row.pack(anchor="w", pady=(4, 0))

        self.intuitiveness_model_label = tk.Label(
            meta_row,
            text="Model: --",
            fg="#0284c7",
            bg="#ffffff",
            font=("Consolas", 9, "bold")
        )
        self.intuitiveness_model_label.pack(side="left", padx=(0, 16))

        self.intuitiveness_date_label = tk.Label(
            meta_row,
            text="Evaluated: --",
            fg="#64748b",
            bg="#ffffff",
            font=("Consolas", 9)
        )
        self.intuitiveness_date_label.pack(side="left")

        btn_box = tk.Frame(header_top, bg="#ffffff")
        btn_box.pack(side="right")

        self.btn_run_eval = ttk.Button(
            btn_box,
            text="▶ Run Evaluation",
            command=self._trigger_background_evaluation,
            style="Primary.TButton"
        )
        self.btn_run_eval.pack(side="right")

        # 2. Per-Controller Benchmark Table Card
        table_card = tk.Frame(scrollable_frame, bg="#ffffff", padx=16, pady=14)
        table_card.pack(fill="x", padx=12, pady=(0, 10))

        tk.Label(
            table_card,
            text="11-Scenario Comprehensive Benchmark Results",
            fg="#0f172a",
            bg="#ffffff",
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(0, 8))

        columns = (
            "controller", "dii", "c1", "c2", "c3", "c4", "r_decoup",
            "rms_jerk", "flips", "wave", "cut_in", "min_gap", "collisions"
        )
        self.intuitiveness_tree = ttk.Treeview(
            table_card,
            columns=columns,
            show="headings",
            height=5,
            style="Intuitiveness.Treeview"
        )

        col_configs = [
            ("controller", "Controller", 130, "w"),
            ("dii", "DII (0-100)", 80, "center"),
            ("c1", "C1 Approp", 70, "center"),
            ("c2", "C2 Smooth", 70, "center"),
            ("c3", "C3 Calm", 70, "center"),
            ("c4", "C4 Comfort", 70, "center"),
            ("r_decoup", "R-Decoup", 75, "center"),
            ("rms_jerk", "RMS Jerk", 85, "center"),
            ("flips", "Flips/min", 70, "center"),
            ("wave", "Wave Ratio", 80, "center"),
            ("cut_in", "Cut-In (s_f/X)", 95, "center"),
            ("min_gap", "Min Gap", 75, "center"),
            ("collisions", "Collisions", 70, "center"),
        ]

        for cid, head, w, align in col_configs:
            self.intuitiveness_tree.heading(cid, text=head)
            self.intuitiveness_tree.column(cid, width=w, anchor=align)

        self.intuitiveness_tree.pack(fill="x", expand=True)

        self.intuitiveness_tree.tag_configure("rl_row", background="#f0fdf4", foreground="#16a34a")
        self.intuitiveness_tree.tag_configure("ref_row", background="#eff6ff", foreground="#1d4ed8")
        self.intuitiveness_tree.tag_configure("norm_row", background="#ffffff", foreground="#0f172a")

        # 3. Verdict & Named Criteria Card
        verdict_card = tk.Frame(scrollable_frame, bg="#ffffff", padx=16, pady=14)
        verdict_card.pack(fill="x", padx=12, pady=(0, 16))

        # Verdict Header Banner
        banner_frame = tk.Frame(verdict_card, bg="#ffffff")
        banner_frame.pack(fill="x", pady=(0, 10))

        vbox_left = tk.Frame(banner_frame, bg="#ffffff")
        vbox_left.pack(side="left")

        tk.Label(
            vbox_left,
            text="Autonomous Policy Intuitiveness Verdict",
            fg="#0f172a",
            bg="#ffffff",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w")

        self.verdict_sublabel = tk.Label(
            vbox_left,
            text="Criteria dynamically evaluated from multi-scenario benchmark logs.",
            fg="#64748b",
            bg="#ffffff",
            font=("Segoe UI", 8)
        )
        self.verdict_sublabel.pack(anchor="w", pady=(2, 0))

        self.verdict_label = tk.Label(
            banner_frame,
            text="--",
            fg="#64748b",
            bg="#f1f5f9",
            font=("Consolas", 14, "bold"),
            padx=14,
            pady=4
        )
        self.verdict_label.pack(side="right")

        # Named Criteria Grid
        crit_grid = tk.Frame(verdict_card, bg="#ffffff")
        crit_grid.pack(fill="x", pady=(6, 0))
        crit_grid.columnconfigure(1, weight=1)

        row_idx = 0
        for key, spec in INTUITIVENESS_CRITERIA_CONFIG.items():
            badge_lbl = tk.Label(
                crit_grid,
                text="--",
                fg="#64748b",
                bg="#f1f5f9",
                font=("Consolas", 9, "bold"),
                width=6,
                pady=2
            )
            badge_lbl.grid(row=row_idx, column=0, padx=(0, 10), pady=4, sticky="w")
            setattr(self, f"crit_badge_{key}", badge_lbl)

            info_frame = tk.Frame(crit_grid, bg="#ffffff")
            info_frame.grid(row=row_idx, column=1, sticky="w", pady=4)

            tk.Label(
                info_frame,
                text=f"{spec['title']} (Target: {spec['target']})",
                fg="#0f172a",
                bg="#ffffff",
                font=("Segoe UI", 9, "bold")
            ).pack(anchor="w")

            tk.Label(
                info_frame,
                text=spec['desc'],
                fg="#64748b",
                bg="#ffffff",
                font=("Segoe UI", 8)
            ).pack(anchor="w")

            val_lbl = tk.Label(
                crit_grid,
                text="--",
                fg="#0284c7",
                bg="#ffffff",
                font=("Consolas", 9, "bold")
            )
            val_lbl.grid(row=row_idx, column=2, padx=(10, 0), pady=4, sticky="e")
            setattr(self, f"crit_val_{key}", val_lbl)

            row_idx += 1

    def _trigger_background_evaluation(self):
        if getattr(self, '_eval_running', False):
            return
        self._eval_running = True
        self.btn_run_eval.config(state="disabled", text="⏳ Running Evaluation...")
        if hasattr(self, 'status_bar') and self.status_bar:
            self.status_bar.config(
                text="Running full 10-scenario Driver Intuitiveness evaluation suite in background...",
                fg="#0284c7"
            )

        threading.Thread(target=self._run_evaluation_worker, daemon=True).start()

    def _run_evaluation_worker(self):
        try:
            from evaluation.driver_intuitiveness import run_driver_intuitiveness_suite
            from simulation.config import DEFAULT_SIM_PARAMS
            active_model = getattr(self, 'active_model_path', '')
            if not active_model or not os.path.exists(active_model):
                active_model = resolve_model_path('td3_accel_agent.zip')

            sim_params = dict(DEFAULT_SIM_PARAMS)
            if hasattr(self, 'entries'):
                if 'sensor_delay' in self.entries:
                    try:
                        sim_params['sensor_delay'] = float(self.entries['sensor_delay'].get())
                    except Exception:
                        pass
                if 'sensor_noise' in self.entries:
                    try:
                        sim_params['sensor_noise'] = float(self.entries['sensor_noise'].get())
                    except Exception:
                        pass

            run_driver_intuitiveness_suite(model_path=active_model, sim_params=sim_params)
            self.master.after(0, self._on_evaluation_success)
        except Exception as e:
            self.master.after(0, lambda err=e: self._on_evaluation_error(err))

    def _on_evaluation_success(self):
        self._eval_running = False
        self.btn_run_eval.config(state="normal", text="▶ Run Evaluation")
        self._load_intuitiveness_log()
        if hasattr(self, 'status_bar') and self.status_bar:
            self.status_bar.config(
                text="✓ Driver Intuitiveness evaluation completed and metrics updated.",
                fg="#16a34a"
            )

    def _on_evaluation_error(self, err):
        self._eval_running = False
        self.btn_run_eval.config(state="normal", text="▶ Run Evaluation")
        self._log_error(f"Evaluation failed: {err}")

    def _load_intuitiveness_log(self):
        log_path = os.path.join(str(PROJECT_ROOT), "logs", "driver_intuitiveness.json")
        if not os.path.exists(log_path):
            return

        try:
            with open(log_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            meta = data.get("metadata", {})
            model_path = meta.get("evaluated_model", "")
            model_name = os.path.basename(model_path) if model_path else "Unknown Model"
            timestamp = meta.get("timestamp", "Unknown Date")

            if hasattr(self, "intuitiveness_model_label"):
                self.intuitiveness_model_label.config(text=f"Model: {model_name}")
            if hasattr(self, "intuitiveness_date_label"):
                self.intuitiveness_date_label.config(text=f"Evaluated: {timestamp}")

            overall = data.get("overall", {})
            if hasattr(self, "intuitiveness_tree"):
                for item in self.intuitiveness_tree.get_children():
                    self.intuitiveness_tree.delete(item)

                controllers_display = [
                    ("ACC", "ACC"),
                    ("BCC", "BCC"),
                    ("ACC+BCC", "ACC+BCC"),
                    ("RL", "RL (TD3)"),
                    ("IDM_gap_matched", "IDM (Reference)"),
                ]

                for key, disp_name in controllers_display:
                    row_data = overall.get(key)
                    if not row_data:
                        continue
                    raw = row_data.get("raw", {})
                    dii = f"{row_data.get('DII', 0.0):.1f}"
                    c1 = f"{row_data.get('C1', 0.0):.2f}"
                    c2 = f"{row_data.get('C2', 0.0):.2f}"
                    c3 = f"{row_data.get('C3', 0.0):.2f}"
                    c4 = f"{row_data.get('C4', 0.0):.2f}"
                    r_dec = f"{row_data.get('rear_decoupling', raw.get('rear_decoupling', 1.0)):.2f}"
                    rms_j = f"{raw.get('rms_jerk', 0.0):.2f} m/s³"
                    flips = f"{raw.get('sign_changes_per_min', 0.0):.1f}"
                    wave = f"{raw.get('wave_ratio', 0.0):.2f}x"
                    ci_ratio = raw.get('max_x_ratio', row_data.get('cut_in', {}).get('max_x_ratio', 0.0))
                    cut_in_str = f"{ci_ratio:.2f}x"
                    mg = f"{raw.get('min_gap', 0.0):.2f} m"
                    cols = f"{raw.get('collisions', 0)}"

                    tag = "rl_row" if key == "RL" else "ref_row" if "IDM" in key else "norm_row"
                    self.intuitiveness_tree.insert(
                        "", "end",
                        values=(disp_name, dii, c1, c2, c3, c4, r_dec, rms_j, flips, wave, cut_in_str, mg, cols),
                        tags=(tag,)
                    )

            # Compute and update verdict and criteria
            self._compute_and_update_verdict(overall)

        except Exception as e:
            self._log_error(f"Error loading intuitiveness log: {e}")

    def _compute_and_update_verdict(self, overall):
        rl_data = overall.get("RL")
        if not rl_data or not hasattr(self, "verdict_label"):
            return

        all_passed = True
        for key, spec in INTUITIVENESS_CRITERIA_CONFIG.items():
            passed = bool(spec['eval'](rl_data, overall, overall.get('IDM_gap_matched', {})))
            if not passed:
                all_passed = False

            lbl_badge = getattr(self, f"crit_badge_{key}", None)
            lbl_val = getattr(self, f"crit_val_{key}", None)

            if lbl_badge:
                if passed:
                    lbl_badge.config(text="PASS", fg="#16a34a", bg="#dcfce7")
                else:
                    lbl_badge.config(text="FAIL", fg="#dc2626", bg="#fee2e2")
            if lbl_val:
                lbl_val.config(text=spec['format_val'](rl_data, overall))

        # Final verdict text: "The text must never be typed in."
        verdict_str = "INTUITIVE" if all_passed else "NOT INTUITIVE"
        if all_passed:
            self.verdict_label.config(
                text=verdict_str,
                fg="#16a34a",
                bg="#dcfce7"
            )
            if hasattr(self, "verdict_sublabel"):
                self.verdict_sublabel.config(
                    text="Policy satisfies all 5 automotive comfort, safety & intuitiveness criteria.",
                    fg="#15803d"
                )
        else:
            self.verdict_label.config(
                text=verdict_str,
                fg="#dc2626",
                bg="#fee2e2"
            )
            if hasattr(self, "verdict_sublabel"):
                self.verdict_sublabel.config(
                    text="Policy failed one or more intuitiveness / safety criteria. Model retraining required.",
                    fg="#b91c1c"
                )

    def _log_error(self, message):
        print(f"[GUI ERROR] {message}", file=sys.stderr)
        if hasattr(self, 'status_bar') and self.status_bar:
            self.status_bar.config(text=f"⚠ {message}", fg="#dc2626")

    def _on_notebook_tab_changed(self, _event=None):
        try:
            if hasattr(self, 'notebook'):
                active_tab_idx = self.notebook.index(self.notebook.select())
                if active_tab_idx == 1:
                    self._update_realtime_telemetry()
                elif active_tab_idx == 2:
                    self._load_intuitiveness_log()
        except Exception as e:
            self._log_error(f"Tab switch update failed: {e}")

    def run_simulation(self):
        # Get parameter values from entry fields
        args = []
        param_keys = ["car_number", "kd", "kv", "kc", "v_des", "max_v", "min_v", "min_dis", "reaction_time", "headway_time", "max_a", "min_a", "min_gap", "dt"]
        for key in param_keys:
            val = self.entries[key].get()
            try:
                val = float(val) if '.' in val or 'e' in val.lower() else int(val)
            except Exception:
                val = 0
            args.append(val)

        self.dt = args[-1]
        init_params = args[:-1]
        sensor_delay = float(self.entries['sensor_delay'].get()) if 'sensor_delay' in self.entries else 0.0
        sensor_noise = float(self.entries['sensor_noise'].get()) if 'sensor_noise' in self.entries else 0.0

        # Initialize cities
        self.city_acc.init(*init_params, dt=self.dt, model='ACC', sensor_delay=sensor_delay, sensor_noise=sensor_noise)
        self.city_bcc.init(*init_params, dt=self.dt, model='BCC', sensor_delay=sensor_delay, sensor_noise=sensor_noise)
        self.city_accbcc.init(*init_params, dt=self.dt, model='ACC+BCC', sensor_delay=sensor_delay, sensor_noise=sensor_noise)
        self.city_rl.init(*init_params, dt=self.dt, model='ACC', sensor_delay=sensor_delay, sensor_noise=sensor_noise)

        # Update painters with new city elements
        self.painter_acc.set_elements(self.city_acc.roads, self.city_acc.cars)
        self.painter_bcc.set_elements(self.city_bcc.roads, self.city_bcc.cars)
        self.painter_accbcc.set_elements(self.city_accbcc.roads, self.city_accbcc.cars)
        self.painter_rl.set_elements(self.city_rl.roads, self.city_rl.cars)

        # Reset live intuitiveness statistics & tiles
        if hasattr(self, 'live_tiles'):
            for name in self.live_tiles:
                self.running_intuitiveness_stats[name] = {'min_gap': float('inf'), 'collisions': 0}
                for tile in self.live_tiles[name].values():
                    tile.config(text="--")

        # Check if a benchmark scenario is selected from the dropdown
        sel_idx = self.scenario_combobox.current() if hasattr(self, 'scenario_combobox') else 0
        if sel_idx > 0 and sel_idx <= len(self.benchmark_scenarios):
            sc = self.benchmark_scenarios[sel_idx - 1]

            # Configure lead velocity profile
            lead_profile = []
            if sc['type'] == 'csv':
                lead_profile = load_csv_profile(sc['csv_file'])
            elif sc['type'] == 'synthetic':
                lead_profile = sc['profile']
            elif sc['type'] == 'wave':
                lead_profile = [
                    (t, 15.0 + 4.0 * np.sin(2 * np.pi * t / 15.0))
                    for t in np.arange(0, sc['dur'] + 1.0, 0.5)
                ]

            follower_profile = sc.get('follower_profile', None)
            rear_cutout_time = sc.get('rear_cutout_time', None)
            car_velocity_profiles = sc.get('car_velocity_profiles', None)
            braking_car_idx = sc.get('human_car_index', sc.get('braking_car_index', None))
            human_lead = sc.get('human_lead', False) or sc.get('reckless_lead', False)
            human_trailing = sc.get('human_trailing', False) or sc.get('reckless_trailing', False)

            if sc.get('random_speed_shifts') and braking_car_idx is not None:
                # Generate a dynamic randomized speed profile for this run
                fresh_profile = generate_random_speed_profile(
                    t_start=5.0,
                    dur=sc.get('dur', 40.0),
                    v_init=sc.get('v_des', 15.0),
                    seed=None
                )
                car_velocity_profiles = {braking_car_idx: fresh_profile}
                follower_profile = list(fresh_profile)

            for city in [self.city_acc, self.city_bcc, self.city_accbcc, self.city_rl]:
                city.lead_velocity_profile = list(lead_profile) if lead_profile else []
                city.follower_velocity_profile = list(follower_profile) if follower_profile else []
                city.rear_cutout_time = rear_cutout_time
                city.car_velocity_profiles = dict(car_velocity_profiles) if car_velocity_profiles else {}
                self._apply_car_identities(city, sc)

            # Configure RL mode: car 0 is leader, any human/scripted car is not RL
            for i, car in enumerate(self.city_rl.cars):
                if i == 0 or getattr(car, 'is_human', False) or (i == len(self.city_rl.cars) - 1 and follower_profile and braking_car_idx is None):
                    car.is_rl = False
                    car.mode = 'ACC'
                else:
                    car.is_rl = True
                    car.rl_action = 0.0
                    car.color = "#22c55e"
                    car.original_color = "#22c55e"

            mixed = sc.get('mixed_traffic', False)
            human_str = ""
            if mixed:
                human_str = " | 🚗 50% Auto + 50% Diverse Human IDM"
            elif human_lead and human_trailing:
                human_str = " | 👤 Dual Human Drivers (Red [HUMAN])"
            elif human_lead:
                human_str = " | 👤 Human Lead Driver (Red [HUMAN])"
            elif human_trailing:
                human_str = " | 👤 Human Rear Driver (Red [HUMAN])"
            elif braking_car_idx is not None:
                human_str = f" | 👤 Car #{braking_car_idx + 1} Human Driver (Red [HUMAN])"

            if hasattr(self, 'status_bar') and self.status_bar:
                self.status_bar.config(
                    text=f"▶ Running {sc['name']} (Dur: {sc['dur']:.0f}s, Target: {sc['v_des']:.1f} m/s){human_str}",
                    fg="#f87171" if human_str else "#38bdf8"
                )
        else:
            for city in [self.city_acc, self.city_bcc, self.city_accbcc, self.city_rl]:
                city.lead_velocity_profile = []
                city.follower_velocity_profile = []
                city.rear_cutout_time = None
                city.car_velocity_profiles = {}
                self._apply_car_identities(city, None)

            # Set cars to RL mode (except the lead car)
            for i, car in enumerate(self.city_rl.cars):
                if i > 0:
                    car.is_rl = True
                    car.rl_action = 0.0
                    car.color = "#22c55e"
                    car.original_color = "#22c55e"
                else:
                    car.is_rl = False
                    car.mode = 'ACC'

            # Handle velocity profiles if enabled
            if self.use_velocity_profile.get():
                self.load_velocity_profile()
                for city in [self.city_acc, self.city_bcc, self.city_accbcc, self.city_rl]:
                    city.lead_velocity_profile = self.ego_velocity_profile
                    city.follower_velocity_profile = self.ego_velocity_profile_1
                    city.rear_cutout_time = None
            else:
                for city in [self.city_acc, self.city_bcc, self.city_accbcc, self.city_rl]:
                    city.lead_velocity_profile = []
                    city.follower_velocity_profile = []
                    city.rear_cutout_time = None
            if hasattr(self, 'status_bar') and self.status_bar:
                self.status_bar.config(
                    text="▶ Running Free Manual Simulation",
                    fg="#94a3b8"
                )

        # Force immediate canvas repaint with newly configured car colors
        for painter in self.painters:
            if painter:
                painter.repaint()

        # Refresh real-time telemetry artists with new car fleet & colors
        if hasattr(self, 'telemetry_canvas'):
            self._init_telemetry_artists()

        self.current_step = 0
        self.start_timer()

    def _update_live_intuitiveness_tiles(self):
        if not hasattr(self, 'live_tiles') or not self.live_tiles:
            return

        # Check data sufficiency (at least 3 steps of simulation)
        if getattr(self, 'current_step', 0) < 3:
            for name in self.live_tiles:
                for tile in self.live_tiles[name].values():
                    if tile.cget("text") != "--":
                        tile.config(text="--")
            return

        dt = getattr(self, 'dt', 0.1)
        controllers = [
            ("ACC", self.city_acc),
            ("BCC", self.city_bcc),
            ("ACC+BCC", self.city_accbcc),
            ("RL", self.city_rl),
        ]

        for name, city in controllers:
            if name not in self.live_tiles or not city.cars or len(city.cars) < 2:
                continue

            tiles = self.live_tiles[name]
            stats = self.running_intuitiveness_stats.setdefault(name, {'min_gap': float('inf'), 'collisions': 0})
            road_len = city.roads[0].length if city.roads else 1000.0

            # 1. Step gaps for follower cars using the evaluation's gap calculation
            step_gaps = []
            for car in city.cars[1:]:
                cars_same = [c for c in city.cars if c.current_road == car.current_road and c != car]
                def gap_to(other):
                    g = (car.pos - other.pos) % road_len
                    return g if g > 0 else float('inf')
                front = min(cars_same, key=gap_to, default=None)
                fg = (car.pos - front.pos - front.length) % road_len if front else road_len
                step_gaps.append(fg)

            if step_gaps:
                cur_min_g = min(step_gaps)
                if cur_min_g < stats['min_gap']:
                    stats['min_gap'] = cur_min_g
                if (cur_min_g < 0.5) or getattr(city, 'collided_this_step', False):
                    stats['collisions'] += 1

            # 2. RMS Jerk across all followers (diff of acc_history / dt)
            all_jerks = []
            for car in city.cars[1:]:
                accs = np.array(car.acc_history, dtype=np.float64)
                if len(accs) > 1:
                    all_jerks.extend((np.diff(accs) / dt).tolist())
            rms_jerk = float(np.sqrt(np.mean(np.array(all_jerks) ** 2))) if all_jerks else 0.0

            # 3. Sign flips per minute (ignoring |a| <= 0.1 deadband)
            flips_list = []
            num_steps = len(city.cars[1].acc_history) if len(city.cars) > 1 else self.current_step
            for car in city.cars[1:]:
                active_signs = [np.sign(a) for a in car.acc_history if abs(a) > 0.1]
                flips = sum(1 for k in range(1, len(active_signs)) if active_signs[k] != active_signs[k - 1])
                flips_list.append(flips)
            elapsed_min = max(0.01, (num_steps - 1) * dt / 60.0)
            sign_flips_per_min = (float(np.mean(flips_list)) if flips_list else 0.0) / elapsed_min

            # 4. Wave Ratio: max follower decel / max(leader decel, 0.1)
            leader_acc = np.array(city.cars[0].acc_history, dtype=np.float64) if city.cars else np.array([])
            max_lead_decel = float(np.max(np.maximum(0.0, -leader_acc))) if len(leader_acc) > 0 else 0.0
            all_foll_acc = []
            for car in city.cars[1:]:
                all_foll_acc.extend(car.acc_history)
            max_foll_decel = float(np.max(np.maximum(0.0, -np.array(all_foll_acc)))) if all_foll_acc else 0.0
            eff_lead_decel = max(max_lead_decel, 0.1)
            wave_ratio = max_foll_decel / eff_lead_decel

            # 5. Update labels
            tiles['jerk'].config(text=f"{rms_jerk:.2f} m/s³")
            tiles['flips'].config(text=f"{sign_flips_per_min:.1f} /min")
            tiles['wave'].config(text=f"{wave_ratio:.2f}x")
            mg = stats['min_gap']
            tiles['gap'].config(text=f"{mg:.2f} m" if mg < 1e5 else "--")
            tiles['col'].config(text=f"{stats['collisions']}")

    def update_simulation(self):
        dt = getattr(self, 'dt', 0.1)
        try:
            self.current_step += 1
            
            # Handle standard logic for ACC, BCC, and ACC+BCC
            self.city_acc.set_leader_stop(self.leader_stop)
            self.city_acc.set_follower_stop(self.follower_stop)
            self.city_bcc.set_leader_stop(self.leader_stop)
            self.city_bcc.set_follower_stop(self.follower_stop)
            self.city_accbcc.set_leader_stop(self.leader_stop)
            self.city_accbcc.set_follower_stop(self.follower_stop)
            
            self.city_acc.run(dt)
            self.city_bcc.run(dt)
            self.city_accbcc.run(dt)

            # Handle RL Agent Logic
            if self.model_loaded and self.city_rl.cars:
                self.city_rl.set_leader_stop(self.leader_stop)
                self.city_rl.set_follower_stop(self.follower_stop)
                
                try:
                    obs = self._get_rl_observation(self.city_rl)
                    action, _ = self.model.predict(obs, deterministic=True)
                    for i, car in enumerate(self.city_rl.cars[1:]):
                        if i < len(action):
                            car.rl_action = float(action[i][0])
                except Exception as e:
                    if self.current_step <= 1: 
                        print(f"RL Prediction/Observation error: {e}")
                
                self.city_rl.run(dt)

            # Redraw all painters
            for p in self.painters:
                p.repaint()

            # Update metrics and energy labels
            total_energy_acc = sum(car.energy_used for car in self.city_acc.cars)
            total_energy_bcc = sum(car.energy_used for car in self.city_bcc.cars)
            total_energy_accbcc = sum(car.energy_used for car in self.city_accbcc.cars)
            total_energy_rl = sum(car.energy_used for car in self.city_rl.cars)

            avg_energy_acc = total_energy_acc / len(self.city_acc.cars) if self.city_acc.cars else 0.0
            avg_energy_bcc = total_energy_bcc / len(self.city_bcc.cars) if self.city_bcc.cars else 0.0
            avg_energy_accbcc = total_energy_accbcc / len(self.city_accbcc.cars) if self.city_accbcc.cars else 0.0
            avg_energy_rl = total_energy_rl / len(self.city_rl.cars) if self.city_rl.cars else 0.0

            if hasattr(self, 'energy_label_acc') and self.energy_label_acc:
                self.energy_label_acc.config(text=f"Energy {total_energy_acc:.4f} kWh")
            if hasattr(self, 'energy_label_bcc') and self.energy_label_bcc:
                self.energy_label_bcc.config(text=f"Energy {total_energy_bcc:.4f} kWh")
            if hasattr(self, 'energy_label_accbcc') and self.energy_label_accbcc:
                self.energy_label_accbcc.config(text=f"Energy {total_energy_accbcc:.4f} kWh")
            if hasattr(self, 'energy_label_rl') and self.energy_label_rl:
                self.energy_label_rl.config(text=f"Energy {total_energy_rl:.4f} kWh")

            def get_avg_v(city):
                return sum(car.velocity for car in city.cars) / len(city.cars) if city.cars else 0.0

            # Updated road card metadata: Avg Energy and Avg Velocity (number of cars removed)
            self.meta_acc.config(text=f"Avg Energy: {avg_energy_acc:.4f} kWh  |  Avg Velocity: {get_avg_v(self.city_acc):.2f} m/s")
            self.meta_bcc.config(text=f"Avg Energy: {avg_energy_bcc:.4f} kWh  |  Avg Velocity: {get_avg_v(self.city_bcc):.2f} m/s")
            self.meta_accbcc.config(text=f"Avg Energy: {avg_energy_accbcc:.4f} kWh  |  Avg Velocity: {get_avg_v(self.city_accbcc):.2f} m/s")
            self.meta_rl.config(text=f"Avg Energy: {avg_energy_rl:.4f} kWh  |  Avg Velocity: {get_avg_v(self.city_rl):.2f} m/s")

            # Global metrics strip update if present
            if hasattr(self, 'metric_value_total') and self.metric_value_total is not None:
                total_energy_all = total_energy_acc + total_energy_bcc + total_energy_accbcc + total_energy_rl
                self.metric_value_total.config(text=f"{total_energy_all:08.4f} kWh")
            if hasattr(self, 'metric_value_vel') and self.metric_value_vel is not None:
                self.metric_value_vel.config(text=f"{get_avg_v(self.city_rl):05.2f} m/s")

            # Live status bar speed update for human-driven vehicle
            if hasattr(self, 'status_bar') and self.status_bar:
                sel_idx = self.scenario_combobox.current() if hasattr(self, 'scenario_combobox') else 0
                if sel_idx > 0 and sel_idx <= len(self.benchmark_scenarios):
                    sc = self.benchmark_scenarios[sel_idx - 1]
                    human_idx = sc.get('human_car_index', sc.get('braking_car_index', None))
                    if human_idx is not None and len(self.city_rl.cars) > human_idx:
                        h_car = self.city_rl.cars[human_idx]
                        cur_t = self.current_step * dt
                        self.status_bar.config(
                            text=f"▶ {sc['name']} | t = {cur_t:.1f}s | 👤 Car #{human_idx + 1} (Human) Speed: {h_car.velocity:.1f} m/s (acc: {h_car.acceleration:+.2f} m/s²)",
                            fg="#f87171"
                        )

            # Capture video frame if recording is active
            if hasattr(self, "recorder") and self.recorder.is_recording:
                target = getattr(self, "root", self.master)
                self.recorder.capture_frame(target)
                if self.recorder.frame_count % 10 == 0:
                    self.record_status_label.config(text=f"🔴 Rec: {self.recorder.frame_count} frames")

            # Stream live real-time telemetry if user is viewing Tab 2
            if hasattr(self, "notebook"):
                try:
                    active_tab_idx = self.notebook.index(self.notebook.select())
                    if active_tab_idx == 1 and (self.current_step % 2 == 0):
                        self._update_realtime_telemetry()
                except Exception:
                    pass

            # Update live intuitiveness tiles on Tab 1 (guarded against exceptions)
            try:
                self._update_live_intuitiveness_tiles()
            except Exception as e_tiles:
                self._log_error(f"Live intuitiveness tiles error: {e_tiles}")

        except Exception as e:
            self._log_error(f"Simulation step error: {e}")
        finally:
            # Rule: update_simulation must always reschedule itself unconditionally
            self.timer = self.master.after(int(dt * 1000), self.update_simulation)

    def _get_rl_observation(self, city):
        v_des = getattr(city, 'v_des', 15.0)
        m = getattr(self, 'model', getattr(self, 'rl_model', None))
        obs_dim = getattr(getattr(m, 'observation_space', None), 'shape', [6])[0] if m is not None else 6
        return AccelTrafficEnv.get_city_obs(city, v_des, obs_dim=obs_dim)

    def plot_vel_acc_profiles(self):
        dt = getattr(self, 'dt', 0.1)

        fig, axes = plt.subplots(4, 3, figsize=(16, 12), sharex='col')

        models = [
            ("ACC", self.city_acc),
            ("BCC", self.city_bcc),
            ("ACC+BCC Integration", self.city_accbcc),
            ("RL Direct Acceleration", self.city_rl)
        ]

        min_dis = getattr(self, 'min_dis', 6.0)

        for row, (name, city) in enumerate(models):
            # 1. Velocity (Col 0)
            for idx, car in enumerate(city.cars):
                time_axis = [dt * i for i in range(len(car.vel_history))]
                is_rec = getattr(car, 'is_reckless', False)
                if is_rec:
                    color = "#ef4444"
                    linewidth = 1.8
                elif idx == 0:
                    color = "#38bdf8"
                    linewidth = 1.3
                elif getattr(car, 'is_rl', False) or idx == 1:
                    color = "#22c55e"
                    linewidth = 1.4
                elif idx == len(city.cars) - 1:
                    color = "#94a3b8"
                    linewidth = 1.1
                else:
                    color = "#64748b"
                    linewidth = 0.8
                axes[row, 0].plot(time_axis, car.vel_history, color=color, linewidth=linewidth)
            
            axes[row, 0].set_title(f"{name} Velocity")
            axes[row, 0].set_ylabel("Velocity (m/s)")
            axes[row, 0].grid(True)
            if row == 3: axes[row, 0].set_xlabel("Time (s)")

            # 2. Acceleration (Col 1)
            for idx, car in enumerate(city.cars):
                time_axis = [dt * i for i in range(len(car.acc_history))]
                is_rec = getattr(car, 'is_reckless', False)
                if is_rec:
                    color = "#ef4444"
                    linewidth = 1.8
                elif idx == 0:
                    color = "#38bdf8"
                    linewidth = 1.3
                elif getattr(car, 'is_rl', False) or idx == 1:
                    color = "#22c55e"
                    linewidth = 1.4
                elif idx == len(city.cars) - 1:
                    color = "#94a3b8"
                    linewidth = 1.1
                else:
                    color = "#64748b"
                    linewidth = 0.8
                axes[row, 1].plot(time_axis, car.acc_history, color=color, linewidth=linewidth)
                
            axes[row, 1].set_title(f"{name} Acceleration")
            axes[row, 1].set_ylabel("Accel (m/s²)")
            axes[row, 1].grid(True)
            if row == 3: axes[row, 1].set_xlabel("Time (s)")

            # 3. Inter-Vehicle Gap (Col 2)
            for idx, car in enumerate(city.cars):
                if idx == 0:
                    continue
                time_axis = [dt * i for i in range(len(car.gap_history))]
                is_rec = getattr(car, 'is_reckless', False)
                if is_rec:
                    color = "#ef4444"
                    linewidth = 1.8
                elif getattr(car, 'is_rl', False) or idx == 1:
                    color = "#22c55e"
                    linewidth = 1.4
                elif idx == len(city.cars) - 1:
                    color = "#94a3b8"
                    linewidth = 1.1
                else:
                    color = "#64748b"
                    linewidth = 0.8
                axes[row, 2].plot(time_axis, car.gap_history, color=color, linewidth=linewidth)
                
            axes[row, 2].axhline(y=min_dis, color="orange", linestyle="--", linewidth=1.0, alpha=0.8, label=f"min_dis ({min_dis}m)")
            axes[row, 2].set_title(f"{name} Inter-Vehicle Gap")
            axes[row, 2].set_ylabel("Gap (m)")
            axes[row, 2].grid(True)
            if row == 3: axes[row, 2].set_xlabel("Time (s)")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    root = tk.Tk()
    root.title("RL-Enhanced Traffic Simulation")
    app = RLControlWindow(root)
    root.mainloop()
