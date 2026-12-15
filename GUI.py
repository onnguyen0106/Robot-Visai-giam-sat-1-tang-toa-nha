import json
import socket
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle
import numpy as np
from scipy.signal import savgol_filter

ESP32_IP = "192.168.4.1"
ESP32_PORT = 8888
REF_SAMPLE_SPACING_M = 0.15
BATCH_SIZE = 25


class TrajectoryOdometryApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Quỹ đạo Savitzky-Golay, CTE & Odometry Realtime (TCP ESP32)")
        self.root.geometry("1480x900")

        # Chế độ tạo quỹ đạo: "free", "circle", "square"
        self.shape_mode = "free"
        self.is_closed_shape = False
        self.raw_points_real = []
        self.shape_start = None
        self.shape_current = None
        self.is_drawing = False
        self.ref_traj = []

        # Trạng thái tùy chỉnh hình dạng bản đồ (ô xám = vùng cấm vẽ quỹ đạo)
        self.cols = 10
        self.rows = 10
        self.cell_size = 0.25
        self.is_customizing_map = False
        self.blocked_cells = set()       # Tập (col, row) đã lưu thành vùng cấm (màu xám)
        self.draft_blocked_cells = set() # Tập (col, row) đang chỉnh sửa trước khi bấm OK
        self._map_paint_mode = None      # "add" hoặc "remove" khi kéo chuột tô/xóa ô xám

        # Trạng thái chạy 2 chặng cho quỹ đạo khép kín
        self.closed_leg = 0
        self.mid_idx = 0
        self.leg1_done_triggered = False

        # Trạng thái vị trí thực tế (Odometry Midpoint)
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_theta = 0.0
        self.actual_traj_x = []
        self.actual_traj_y = []
        self.last_omega_l = 0.0
        self.last_omega_r = 0.0
        self.last_v = 0.0
        self.last_omega = 0.0

        # Lịch sử vận tốc góc bánh xe & chỉ số CTE
        self.t_start = None
        self.time_hist = []
        self.wl_hist = []
        self.wr_hist = []
        self.cte_hist = []
        self.cur_cte = 0.0
        self.mean_cte = 0.0
        self.rmse_cte = 0.0

        # Trạng thái TCP & luồng đọc phản hồi từ ESP32
        self.tcp_socket = None
        self.is_connected = False
        self.rx_stop_event = threading.Event()
        self.rx_thread = None

        self.is_running_on_esp32 = False
        self.plot_dirty = False
        self.plot_timer_id = None
        self.plot_interval_ms = 50

        self._setup_ui()
        self._start_realtime_plot_loop()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _setup_ui(self):
        left_container = ttk.Frame(self.root, width=430)
        left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 5), pady=10)
        left_container.pack_propagate(False)

        v_canvas = tk.Canvas(left_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            left_container, orient="vertical", command=v_canvas.yview
        )
        control_frame = ttk.Frame(v_canvas)

        control_frame.bind(
            "<Configure>",
            lambda e: v_canvas.configure(scrollregion=v_canvas.bbox("all")),
        )
        v_canvas.create_window((0, 0), window=control_frame, anchor="nw")
        v_canvas.configure(yscrollcommand=scrollbar.set)

        v_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Nhóm 0: Kết nối TCP ESP32 ---
        tcp_box = ttk.LabelFrame(
            control_frame, text=" 0. Kết nối TCP ESP32 ", padding=8
        )
        tcp_box.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(tcp_box, text="IP:").grid(row=0, column=0, sticky=tk.W)
        self.entry_ip = ttk.Entry(tcp_box, width=14)
        self.entry_ip.insert(0, ESP32_IP)
        self.entry_ip.grid(row=0, column=1, padx=4, pady=2)

        ttk.Label(tcp_box, text="Port:").grid(row=0, column=2, sticky=tk.W)
        self.entry_port = ttk.Entry(tcp_box, width=7)
        self.entry_port.insert(0, str(ESP32_PORT))
        self.entry_port.grid(row=0, column=3, padx=4, pady=2)

        self.btn_connect = ttk.Button(
            tcp_box, text="Kết nối TCP", command=self.toggle_tcp_connection
        )
        self.btn_connect.grid(
            row=1, column=0, columnspan=2, sticky="ew", padx=2, pady=(6, 2)
        )

        self.lbl_tcp_status = ttk.Label(
            tcp_box, text="● Chưa kết nối", foreground="red"
        )
        self.lbl_tcp_status.grid(
            row=1, column=2, columnspan=2, padx=6, pady=(6, 2)
        )

        # --- Nhóm 1: Chế độ tạo quỹ đạo, Bản đồ & Golay ---
        map_box = ttk.LabelFrame(
            control_frame,
            text=" 1. Tạo quỹ đạo (Tự do: Golay | Tròn & Vuông: Không Golay) ",
            padding=8,
        )
        map_box.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(map_box, text="Dạng quỹ đạo:").grid(
            row=0, column=0, sticky=tk.W, pady=2
        )
        self.var_shape_mode = tk.StringVar(value="free")
        shape_frame = ttk.Frame(map_box)
        shape_frame.grid(row=0, column=1, columnspan=3, sticky="w", pady=2)
        ttk.Radiobutton(
            shape_frame,
            text="Tự do",
            value="free",
            variable=self.var_shape_mode,
            command=self.on_shape_mode_changed,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(
            shape_frame,
            text="Tròn (đường kính)",
            value="circle",
            variable=self.var_shape_mode,
            command=self.on_shape_mode_changed,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(
            shape_frame,
            text="Vuông (đường chéo)",
            value="square",
            variable=self.var_shape_mode,
            command=self.on_shape_mode_changed,
        ).pack(side=tk.LEFT)

        ttk.Label(map_box, text="Số ô ngang:").grid(
            row=1, column=0, sticky=tk.W, pady=2
        )
        self.entry_cols = ttk.Entry(map_box, width=8)
        self.entry_cols.insert(0, "10")
        self.entry_cols.grid(row=1, column=1, padx=4, pady=2)

        ttk.Label(map_box, text="Số ô dọc:").grid(
            row=1, column=2, sticky=tk.W, pady=2
        )
        self.entry_rows = ttk.Entry(map_box, width=8)
        self.entry_rows.insert(0, "10")
        self.entry_rows.grid(row=1, column=3, padx=4, pady=2)

        ttk.Label(map_box, text="Kích thước ô (m):").grid(
            row=2, column=0, sticky=tk.W, pady=2
        )
        self.entry_cell_size = ttk.Entry(map_box, width=8)
        self.entry_cell_size.insert(0, "0.25")
        self.entry_cell_size.grid(row=2, column=1, padx=4, pady=2)

        ttk.Label(map_box, text="R bo góc (m):").grid(
            row=2, column=2, sticky=tk.W, pady=2
        )
        self.entry_fillet_r = ttk.Entry(map_box, width=8)
        self.entry_fillet_r.insert(0, "0.10")
        self.entry_fillet_r.grid(row=2, column=3, padx=4, pady=2)

        ttk.Label(map_box, text="Bậc đa thức:").grid(
            row=3, column=0, sticky=tk.W, pady=2
        )
        self.entry_poly_k = ttk.Entry(map_box, width=8)
        self.entry_poly_k.insert(0, "3")
        self.entry_poly_k.grid(row=3, column=1, padx=4, pady=2)

        ttk.Label(map_box, text="Cửa sổ lẻ:").grid(
            row=3, column=2, sticky=tk.W, pady=2
        )
        self.entry_win_len = ttk.Entry(map_box, width=8)
        self.entry_win_len.insert(0, "15")
        self.entry_win_len.grid(row=3, column=3, padx=4, pady=2)

        ttk.Button(
            map_box, text="Tạo / Đặt lại Bản đồ", command=self.init_plot
        ).grid(row=4, column=0, columnspan=2, sticky="ew", padx=2, pady=(6, 2))
        ttk.Button(map_box, text="Xóa đường vẽ", command=self.clear_plot).grid(
            row=4, column=2, columnspan=2, sticky="ew", padx=2, pady=(6, 2)
        )

        # Nút tùy chỉnh hình dạng bản đồ (ô xám = vùng không thể vẽ quỹ đạo) & nút OK lưu bản đồ
        self.btn_custom_map = ttk.Button(
            map_box,
            text="Custom bản đồ (ô xám)",
            command=self.toggle_custom_map_mode,
        )
        self.btn_custom_map.grid(
            row=5, column=0, columnspan=2, sticky="ew", padx=2, pady=(4, 2)
        )

        self.btn_ok_map = ttk.Button(
            map_box,
            text="OK (Lưu bản đồ)",
            command=self.confirm_custom_map,
            state=tk.DISABLED,
        )
        self.btn_ok_map.grid(
            row=5, column=2, columnspan=2, sticky="ew", padx=2, pady=(4, 2)
        )

        self.lbl_map_custom_status = ttk.Label(
            map_box,
            text="Vùng xám đã lưu: 0 ô | Bấm 'Custom bản đồ' để chọn ô xám",
            foreground="#555555",
            font=("", 8),
        )
        self.lbl_map_custom_status.grid(
            row=6, column=0, columnspan=4, sticky=tk.W, padx=2, pady=(2, 0)
        )

        # --- Nhóm 2: Hằng số Robot & Pure Pursuit ---
        robot_box = ttk.LabelFrame(
            control_frame,
            text=" 2. Hằng số Robot & Pure Pursuit (gửi sang ESP32) ",
            padding=8,
        )
        robot_box.pack(fill=tk.X, pady=(0, 6))

        robot_defaults = [
            ("r (m):", "0.0325", 0, 0),
            ("L (m):", "0.075", 0, 2),
            ("Ts (s):", "0.050", 0, 4),
            ("v_ref (m/s):", "0.70", 1, 0),
            ("k_max:", "1.00", 1, 2),
            ("Ld (m):", "0.10", 1, 4),
        ]
        self.robot_entries = {}
        for label_txt, default_val, r_idx, c_idx in robot_defaults:
            key = label_txt.split(" (")[0].rstrip(":")
            ttk.Label(robot_box, text=label_txt).grid(
                row=r_idx, column=c_idx, sticky=tk.W, pady=2
            )
            ent = ttk.Entry(robot_box, width=7)
            ent.insert(0, default_val)
            ent.grid(row=r_idx, column=c_idx + 1, padx=(2, 6), pady=2)
            self.robot_entries[key] = ent

        # --- Nhóm 3: Thông số PID + Tiền hướng ---
        pid_box = ttk.LabelFrame(
            control_frame,
            text=" 3. Thông số PID + Tiền hướng (gửi sang ESP32) ",
            padding=8,
        )
        pid_box.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(pid_box, text="Tham số").grid(row=0, column=0, sticky=tk.W)
        ttk.Label(
            pid_box, text="Bánh L", foreground="#1f77b4", font=("", 9, "bold")
        ).grid(row=0, column=1)
        ttk.Label(
            pid_box, text="Bánh R", foreground="#d62728", font=("", 9, "bold")
        ).grid(row=0, column=2)

        pid_rows = [
            ("kp", "2.28", "1.06"),
            ("ki", "12.34", "25.86"),
            ("kd", "0.312", "0.386"),
            ("k_ff", "8.48", "6.88"),
            ("k_acc", "0.002", "0.369"),
            ("c_ff", "16.40", "14.12"),
        ]
        self.pid_entries = {}
        for idx, (param_name, val_l, val_r) in enumerate(pid_rows, start=1):
            ttk.Label(pid_box, text=f"{param_name}:").grid(
                row=idx, column=0, sticky=tk.W, pady=2
            )
            ent_l = ttk.Entry(pid_box, width=10)
            ent_l.insert(0, val_l)
            ent_l.grid(row=idx, column=1, padx=4, pady=2)

            ent_r = ttk.Entry(pid_box, width=10)
            ent_r.insert(0, val_r)
            ent_r.grid(row=idx, column=2, padx=4, pady=2)

            self.pid_entries[param_name] = (ent_l, ent_r)

        btn_action_row = ttk.Frame(control_frame)
        btn_action_row.pack(fill=tk.X, pady=(4, 2))

        self.btn_start = ttk.Button(
            btn_action_row,
            text="Bắt đầu",
            command=self.start_on_esp32,
        )
        self.btn_start.pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4), ipady=4
        )

        self.btn_stop = ttk.Button(
            btn_action_row,
            text="Stop",
            command=self.stop_and_send_stop,
        )
        self.btn_stop.pack(
            side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0), ipady=4
        )

        self.lbl_stream_status = ttk.Label(
            control_frame, text="Trạng thái: Chờ", foreground="#555555"
        )
        self.lbl_stream_status.pack(fill=tk.X, pady=(0, 4))

        # --- Nhóm 4: Phản hồi ESP32, Odometry & Chỉ số CTE Realtime ---
        odom_box = ttk.LabelFrame(
            control_frame,
            text=" 4. Odometry Midpoint & Chỉ số CTE (Realtime) ",
            padding=6,
        )
        odom_box.pack(fill=tk.X, pady=(0, 6))

        self.lbl_wheel_rx = ttk.Label(
            odom_box, text="ω_L: 0.000 rad/s | ω_R: 0.000 rad/s"
        )
        self.lbl_wheel_rx.pack(anchor=tk.W)

        self.lbl_odom_info = ttk.Label(
            odom_box,
            text="x: 0.000 m | y: 0.000 m | θ: 0.000 rad\nv: 0.000 m/s | ω: 0.000 rad/s",
        )
        self.lbl_odom_info.pack(anchor=tk.W, pady=(2, 4))

        cte_grid = ttk.Frame(odom_box)
        cte_grid.pack(fill=tk.X, pady=(2, 4))

        ttk.Label(cte_grid, text="CTE (m):", font=("", 8, "bold")).grid(
            row=0, column=0, sticky=tk.W
        )
        self.lbl_cur_cte = ttk.Label(
            cte_grid,
            text="0.0000",
            foreground="#0055aa",
            font=("Consolas", 9, "bold"),
        )
        self.lbl_cur_cte.grid(row=0, column=1, padx=(2, 8), sticky=tk.W)

        ttk.Label(cte_grid, text="Mean CTE:", font=("", 8, "bold")).grid(
            row=0, column=2, sticky=tk.W
        )
        self.lbl_mean_cte = ttk.Label(
            cte_grid,
            text="0.0000",
            foreground="#d62728",
            font=("Consolas", 9, "bold"),
        )
        self.lbl_mean_cte.grid(row=0, column=3, padx=(2, 8), sticky=tk.W)

        ttk.Label(cte_grid, text="RMSE CTE:", font=("", 8, "bold")).grid(
            row=1, column=0, sticky=tk.W, pady=(2, 0)
        )
        self.lbl_rmse_cte = ttk.Label(
            cte_grid,
            text="0.0000",
            foreground="#007722",
            font=("Consolas", 9, "bold"),
        )
        self.lbl_rmse_cte.grid(
            row=1, column=1, columnspan=3, padx=(2, 0), pady=(2, 0), sticky=tk.W
        )

        ttk.Button(
            odom_box,
            text="Đặt lại về điểm đầu quỹ đạo",
            command=self.reset_odometry_to_start,
        ).pack(fill=tk.X, pady=(4, 0))

        # --- Nhóm 5: Log TX / RX ---
        log_box = ttk.LabelFrame(
            control_frame, text=" 5. Log Gửi (TX) & Nhận (RX) TCP ", padding=6
        )
        log_box.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        log_btn_bar = ttk.Frame(log_box)
        log_btn_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(log_btn_bar, text="Xóa log", command=self.clear_log).pack(
            side=tk.RIGHT
        )

        self.txt_log = tk.Text(
            log_box, height=7, wrap=tk.NONE, font=("Consolas", 8)
        )
        log_scroll_y = ttk.Scrollbar(
            log_box, orient="vertical", command=self.txt_log.yview
        )
        log_scroll_x = ttk.Scrollbar(
            log_box, orient="horizontal", command=self.txt_log.xview
        )
        self.txt_log.configure(
            yscrollcommand=log_scroll_y.set, xscrollcommand=log_scroll_x.set
        )
        self.txt_log.tag_configure("tx", foreground="#0055aa")
        self.txt_log.tag_configure("rx", foreground="#007722")
        self.txt_log.tag_configure("sys", foreground="#666666")

        log_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        log_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.txt_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ==================== 2. HỆ 3 BIỂU ĐỒ REALTIME (BÊN PHẢI) ====================
        right_frame = ttk.Frame(self.root)
        right_frame.pack(
            side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 10), pady=10
        )

        map_plot_frame = ttk.LabelFrame(
            right_frame,
            text=" Quỹ đạo Tham chiếu (0.15m/mẫu) & Quỹ đạo Thực tế ",
            padding=6,
        )
        map_plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        self.fig_xy, self.ax_xy = plt.subplots(figsize=(6.2, 6.2))
        self.canvas_xy = FigureCanvasTkAgg(self.fig_xy, master=map_plot_frame)
        self.canvas_xy.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.canvas_xy.mpl_connect("button_press_event", self.on_mpl_press)
        self.canvas_xy.mpl_connect("motion_notify_event", self.on_mpl_motion)
        self.canvas_xy.mpl_connect("button_release_event", self.on_mpl_release)

        metrics_frame = ttk.Frame(right_frame, width=430)
        metrics_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        omega_box = ttk.LabelFrame(
            metrics_frame,
            text=" Vận tốc góc từng bánh nhận từ ESP32 (ω_L, ω_R) ",
            padding=6,
        )
        omega_box.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 6))

        self.fig_w, self.ax_w = plt.subplots(figsize=(4.5, 3.0))
        self.canvas_w = FigureCanvasTkAgg(self.fig_w, master=omega_box)
        self.canvas_w.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        cte_box = ttk.LabelFrame(
            metrics_frame,
            text=" Biểu đồ CTE, Mean CTE & RMSE CTE (Realtime) ",
            padding=6,
        )
        cte_box.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

        self.fig_cte, self.ax_cte = plt.subplots(figsize=(4.5, 3.0))
        self.canvas_cte = FigureCanvasTkAgg(self.fig_cte, master=cte_box)
        self.canvas_cte.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._create_artist_handles()
        self.init_plot()

    def _create_artist_handles(self):
        self.blocked_patches = []
        (self.line_raw,) = self.ax_xy.plot(
            [], [], "k--", alpha=0.45, linewidth=1.3, label="Nét vẽ thô / đường kéo"
        )
        (self.line_ref,) = self.ax_xy.plot(
            [],
            [],
            "r-o",
            markersize=3.5,
            linewidth=2.0,
            label="Quỹ đạo tham chiếu (0.15m)",
        )
        (self.pt_start,) = self.ax_xy.plot(
            [], [], "go", markersize=6, label="Điểm bắt đầu"
        )
        (self.pt_mid,) = self.ax_xy.plot(
            [], [], "m^", markersize=7, label="Điểm giữa (nửa vòng / chéo)"
        )
        (self.pt_goal,) = self.ax_xy.plot(
            [], [], "rs", markersize=6, label="Điểm đích cuối"
        )
        (self.line_actual,) = self.ax_xy.plot(
            [], [], "b-", linewidth=2.2, label="Quỹ đạo thực tế (Realtime)"
        )
        (self.pt_actual,) = self.ax_xy.plot(
            [], [], "bo", markersize=7, label="Vị trí hiện tại"
        )

        self.ax_w.clear()
        self.ax_w.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
        self.ax_w.set_xlabel("Thời gian (s)")
        self.ax_w.set_ylabel("ω (rad/s)")
        (self.line_wl,) = self.ax_w.plot(
            [], [], color="#1f77b4", linewidth=1.8, label="ω_L (rad/s)"
        )
        (self.line_wr,) = self.ax_w.plot(
            [], [], color="#d62728", linewidth=1.8, label="ω_R (rad/s)"
        )
        self.ax_w.legend(loc="upper right", fontsize=8)
        self.fig_w.tight_layout()

        self.ax_cte.clear()
        self.ax_cte.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
        self.ax_cte.set_xlabel("Thời gian (s)")
        self.ax_cte.set_ylabel("Sai số (m)")
        (self.line_cte,) = self.ax_cte.plot(
            [], [], color="#0055aa", linewidth=1.8, label="CTE (m)"
        )
        (self.line_mean_cte,) = self.ax_cte.plot(
            [], [], color="#d62728", linestyle="--", linewidth=1.5, label="Mean CTE"
        )
        (self.line_rmse_cte,) = self.ax_cte.plot(
            [], [], color="#007722", linestyle="-.", linewidth=1.5, label="RMSE CTE"
        )
        self.ax_cte.legend(loc="upper right", fontsize=8)
        self.fig_cte.tight_layout()

    def _sync_blocked_cells_patches(self):
        for patch in getattr(self, "blocked_patches", []):
            try:
                patch.remove()
            except Exception:
                pass
        self.blocked_patches = []

        active_cells = (
            self.draft_blocked_cells if self.is_customizing_map else self.blocked_cells
        )
        fc = "#9a9a9a" if self.is_customizing_map else "#7f7f7f"
        ec = "#555555" if self.is_customizing_map else "#4a4a4a"
        alpha_val = 0.72 if self.is_customizing_map else 0.85

        for c, r in sorted(active_cells):
            if 0 <= c < self.cols and 0 <= r < self.rows:
                rect = Rectangle(
                    (c * self.cell_size, r * self.cell_size),
                    self.cell_size,
                    self.cell_size,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=0.8,
                    alpha=alpha_val,
                    zorder=1.5,
                )
                self.ax_xy.add_patch(rect)
                self.blocked_patches.append(rect)

    def _start_realtime_plot_loop(self):
        if self.plot_dirty:
            self.plot_dirty = False
            self._sync_artists_data()
        self.plot_timer_id = self.root.after(
            self.plot_interval_ms, self._start_realtime_plot_loop
        )

    def _sync_artists_data(self):
        self._sync_blocked_cells_patches()

        if (
            self.is_drawing
            and self.shape_mode in ("circle", "square")
            and self.shape_start
            and self.shape_current
        ):
            self.line_raw.set_data(
                [self.shape_start[0], self.shape_current[0]],
                [self.shape_start[1], self.shape_current[1]],
            )
        elif len(self.raw_points_real) > 0:
            raw_arr = np.array(self.raw_points_real)
            self.line_raw.set_data(raw_arr[:, 0], raw_arr[:, 1])
        else:
            self.line_raw.set_data([], [])

        if len(self.ref_traj) > 0:
            ref_x = [p["x"] for p in self.ref_traj]
            ref_y = [p["y"] for p in self.ref_traj]
            self.line_ref.set_data(ref_x, ref_y)
            self.pt_start.set_data([ref_x[0]], [ref_y[0]])
            self.pt_goal.set_data([ref_x[-1]], [ref_y[-1]])
            if self.is_closed_shape and 0 <= self.mid_idx < len(self.ref_traj):
                self.pt_mid.set_data(
                    [self.ref_traj[self.mid_idx]["x"]],
                    [self.ref_traj[self.mid_idx]["y"]],
                )
            else:
                self.pt_mid.set_data([], [])
        else:
            self.line_ref.set_data([], [])
            self.pt_start.set_data([], [])
            self.pt_mid.set_data([], [])
            self.pt_goal.set_data([], [])

        if len(self.actual_traj_x) > 0:
            self.line_actual.set_data(self.actual_traj_x, self.actual_traj_y)
            self.pt_actual.set_data(
                [self.actual_traj_x[-1]], [self.actual_traj_y[-1]]
            )
        else:
            self.line_actual.set_data([], [])
            self.pt_actual.set_data([], [])

        self.canvas_xy.draw_idle()

        if len(self.time_hist) > 0:
            t_arr = np.array(self.time_hist)
            self.line_wl.set_data(t_arr, np.array(self.wl_hist))
            self.line_wr.set_data(t_arr, np.array(self.wr_hist))
            self.ax_w.relim()
            self.ax_w.autoscale_view()
        else:
            self.line_wl.set_data([], [])
            self.line_wr.set_data([], [])
        self.canvas_w.draw_idle()

        if len(self.time_hist) > 0 and len(self.cte_hist) > 0:
            t_arr = np.array(self.time_hist)
            cte_arr = np.array(self.cte_hist)
            mean_arr = np.cumsum(cte_arr) / np.arange(1, len(cte_arr) + 1)
            rmse_arr = np.sqrt(
                np.cumsum(cte_arr ** 2) / np.arange(1, len(cte_arr) + 1)
            )

            self.line_cte.set_data(t_arr, cte_arr)
            self.line_mean_cte.set_data(t_arr, mean_arr)
            self.line_rmse_cte.set_data(t_arr, rmse_arr)
            self.ax_cte.relim()
            self.ax_cte.autoscale_view()
        else:
            self.line_cte.set_data([], [])
            self.line_mean_cte.set_data([], [])
            self.line_rmse_cte.set_data([], [])
        self.canvas_cte.draw_idle()

    def _rebuild_grid_and_artists(self):
        self.ax_xy.clear()
        max_x = self.cols * self.cell_size
        max_y = self.rows * self.cell_size

        self.ax_xy.set_xlim(0, max_x)
        self.ax_xy.set_ylim(0, max_y)
        self.ax_xy.set_aspect("equal", adjustable="box")

        xticks = np.arange(0, max_x + self.cell_size * 0.5, self.cell_size)
        yticks = np.arange(0, max_y + self.cell_size * 0.5, self.cell_size)
        self.ax_xy.set_xticks(xticks)
        self.ax_xy.set_yticks(yticks)
        self.ax_xy.grid(
            True, which="both", linestyle="-", linewidth=0.6, color="#d8d8d8"
        )

        self._create_artist_handles()
        self.ax_xy.legend(loc="upper right", fontsize=8)
        self.ax_xy.set_title("Quỹ đạo Tham chiếu (0.15m/mẫu) vs Quỹ đạo Thực tế")
        self.ax_xy.set_xlabel("X (m)")
        self.ax_xy.set_ylabel("Y (m)")
        self._sync_artists_data()

    # ==================== TÙY CHỈNH HÌNH DẠNG BẢN ĐỒ (Ô XÁM CẤM VẼ) ====================
    def _update_map_custom_label(self):
        if not hasattr(self, "lbl_map_custom_status"):
            return
        if self.is_customizing_map:
            self.lbl_map_custom_status.config(
                text=f"Đang chọn ô xám (nháp: {len(self.draft_blocked_cells)} ô) -> bấm 'OK (Lưu bản đồ)'",
                foreground="#b45309",
            )
        else:
            self.lbl_map_custom_status.config(
                text=f"Vùng xám đã lưu: {len(self.blocked_cells)} ô | Không thể vẽ quỹ đạo vào ô xám",
                foreground="#333333",
            )

    def toggle_custom_map_mode(self):
        if self.is_customizing_map:
            # Bấm lại nút custom khi đang chỉnh sửa -> hủy bản nháp và thoát chế độ custom
            self.is_customizing_map = False
            self._map_paint_mode = None
            self.draft_blocked_cells = set()
            self.btn_custom_map.config(text="Custom bản đồ (ô xám)")
            self.btn_ok_map.config(state=tk.DISABLED)
            self._update_map_custom_label()
            self.plot_dirty = True
            self.append_log("SYS", "Đã hủy chỉnh sửa bản đồ (chưa lưu thay đổi).")
            return

        self.is_running_on_esp32 = False
        self.is_drawing = False
        self.is_customizing_map = True
        self._map_paint_mode = None
        self.draft_blocked_cells = set(self.blocked_cells)
        self.btn_custom_map.config(text="Hủy custom")
        self.btn_ok_map.config(state=tk.NORMAL)
        self._update_map_custom_label()
        self.plot_dirty = True
        self.append_log(
            "SYS",
            "Chế độ Custom bản đồ: bấm/kéo chuột trái để tô/bỏ ô xám cấm vẽ, sau đó bấm 'OK (Lưu bản đồ)'.",
        )

    def confirm_custom_map(self):
        if not self.is_customizing_map:
            return
        self.blocked_cells = set(self.draft_blocked_cells)
        self.draft_blocked_cells = set()
        self.is_customizing_map = False
        self._map_paint_mode = None
        self.btn_custom_map.config(text="Custom bản đồ (ô xám)")
        self.btn_ok_map.config(state=tk.DISABLED)
        self._update_map_custom_label()
        self.plot_dirty = True
        self.append_log(
            "SYS",
            f"Đã lưu bản đồ mới với {len(self.blocked_cells)} ô cấm vẽ (màu xám).",
        )

    def _xy_to_cell(self, x: float, y: float):
        if self.cell_size <= 0:
            return None
        col = int(np.floor(x / self.cell_size))
        row = int(np.floor(y / self.cell_size))
        if 0 <= col < self.cols and 0 <= row < self.rows:
            return (col, row)
        return None

    def _toggle_draft_cell_at(self, x: float, y: float, force_mode=None):
        cell = self._xy_to_cell(x, y)
        if cell is None:
            return
        if force_mode is None:
            if cell in self.draft_blocked_cells:
                self.draft_blocked_cells.remove(cell)
                self._map_paint_mode = "remove"
            else:
                self.draft_blocked_cells.add(cell)
                self._map_paint_mode = "add"
        elif force_mode == "add":
            self.draft_blocked_cells.add(cell)
        elif force_mode == "remove":
            self.draft_blocked_cells.discard(cell)
        self._update_map_custom_label()
        self.plot_dirty = True

    def _is_point_in_blocked_cell(self, x: float, y: float) -> bool:
        cell = self._xy_to_cell(x, y)
        return cell is not None and cell in self.blocked_cells

    def _polyline_hits_blocked_cell(self, xs, ys) -> bool:
        xs_arr = np.asarray(xs, dtype=float)
        ys_arr = np.asarray(ys, dtype=float)
        if len(xs_arr) == 0:
            return False
        for px, py in zip(xs_arr, ys_arr):
            if self._is_point_in_blocked_cell(float(px), float(py)):
                return True
        if len(xs_arr) > 1:
            for i in range(len(xs_arr) - 1):
                x0, y0 = float(xs_arr[i]), float(ys_arr[i])
                x1, y1 = float(xs_arr[i + 1]), float(ys_arr[i + 1])
                seg_len = float(np.hypot(x1 - x0, y1 - y0))
                steps = max(2, int(np.ceil(seg_len / (0.25 * self.cell_size))) + 1)
                for t in np.linspace(0.0, 1.0, steps):
                    if self._is_point_in_blocked_cell(
                        x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                    ):
                        return True
        return False

    def _trajectory_hits_blocked_cell(self, traj) -> bool:
        if not traj:
            return False
        xs = [p["x"] for p in traj]
        ys = [p["y"] for p in traj]
        return self._polyline_hits_blocked_cell(xs, ys)

    def _reject_blocked_trajectory(self, reason_msg: str):
        self.raw_points_real = []
        self.shape_start = None
        self.shape_current = None
        self.ref_traj = []
        self.is_closed_shape = False
        self.mid_idx = 0
        self.actual_traj_x = []
        self.actual_traj_y = []
        self.plot_dirty = True
        messagebox.showwarning("Vùng cấm vẽ quỹ đạo", reason_msg)

    def on_shape_mode_changed(self):
        self.shape_mode = self.var_shape_mode.get()
        self.is_drawing = False
        self.shape_start = None
        self.shape_current = None
        self.plot_dirty = True

    def append_log(self, direction: str, text: str):
        tag = "sys"
        prefix = "[SYS]"
        if direction == "TX":
            tag = "tx"
            prefix = "[TX -> ESP32]"
        elif direction == "RX":
            tag = "rx"
            prefix = "[RX <- ESP32]"

        def _write():
            self.txt_log.insert(tk.END, f"{prefix} {text}\n", tag)
            line_count = int(self.txt_log.index("end-1c").split(".")[0])
            if line_count > 300:
                self.txt_log.delete("1.0", f"{line_count - 200}.0")
            self.txt_log.see(tk.END)

        if threading.current_thread() is threading.main_thread():
            _write()
        else:
            self.root.after(0, _write)

    def clear_log(self):
        self.txt_log.delete("1.0", tk.END)

    def _read_map_and_filter_params(self):
        cols = int(self.entry_cols.get().strip())
        rows = int(self.entry_rows.get().strip())
        cell_size = float(self.entry_cell_size.get().strip())
        fillet_r = float(self.entry_fillet_r.get().strip())
        poly_k = int(self.entry_poly_k.get().strip())
        win_len = int(self.entry_win_len.get().strip())

        if cols <= 0 or rows <= 0 or cell_size <= 0:
            raise ValueError("Số ô và kích thước ô phải lớn hơn 0.")
        if fillet_r < 0:
            raise ValueError("Bán kính bo góc phải lớn hơn hoặc bằng 0.")
        if win_len % 2 == 0:
            win_len += 1
        if win_len <= poly_k:
            raise ValueError("Cửa sổ lẻ phải lớn hơn bậc đa thức k.")
        return cols, rows, cell_size, fillet_r, poly_k, win_len

    def init_plot(self):
        self.is_running_on_esp32 = False
        self.closed_leg = 0
        self.is_customizing_map = False
        self._map_paint_mode = None
        self.blocked_cells = set()
        self.draft_blocked_cells = set()
        if hasattr(self, "btn_custom_map"):
            self.btn_custom_map.config(text="Custom bản đồ (ô xám)")
        if hasattr(self, "btn_ok_map"):
            self.btn_ok_map.config(state=tk.DISABLED)

        try:
            cols, rows, cell_size, _, _, _ = self._read_map_and_filter_params()
        except ValueError:
            cols, rows, cell_size = 10, 10, 0.25

        self.cols = cols
        self.rows = rows
        self.cell_size = cell_size
        self.raw_points_real = []
        self.shape_start = None
        self.shape_current = None
        self.ref_traj = []
        self.is_closed_shape = False
        self.mid_idx = 0
        self._update_map_custom_label()
        self.reset_odometry_to_start(redraw=False)
        self._rebuild_grid_and_artists()

    def clear_plot(self):
        self.is_running_on_esp32 = False
        self.closed_leg = 0
        self.is_drawing = False
        self._map_paint_mode = None
        if self.is_customizing_map:
            self.draft_blocked_cells = set()
        self.raw_points_real = []
        self.shape_start = None
        self.shape_current = None
        self.ref_traj = []
        self.is_closed_shape = False
        self.mid_idx = 0
        self._update_map_custom_label()
        self.reset_odometry_to_start(redraw=False)
        self.plot_dirty = True

    def _reset_metrics_history(self):
        self.t_start = None
        self.time_hist = []
        self.wl_hist = []
        self.wr_hist = []
        self.cte_hist = []
        self.cur_cte = 0.0
        self.mean_cte = 0.0
        self.rmse_cte = 0.0
        if hasattr(self, "lbl_cur_cte"):
            self.lbl_cur_cte.config(text="0.0000")
            self.lbl_mean_cte.config(text="0.0000")
            self.lbl_rmse_cte.config(text="0.0000")

    def _set_odom_pose(
        self, x: float, y: float, theta: float, v: float = 0.0, omega: float = 0.0
    ):
        self.odom_x = float(x)
        self.odom_y = float(y)
        self.odom_theta = float(theta)
        self.last_v = float(v)
        self.last_omega = float(omega)
        self.actual_traj_x = [self.odom_x]
        self.actual_traj_y = [self.odom_y]
        if hasattr(self, "lbl_odom_info"):
            self.lbl_odom_info.config(
                text=f"x: {self.odom_x:.3f} m | y: {self.odom_y:.3f} m | θ: {self.odom_theta:.3f} rad\n"
                f"v: {self.last_v:.3f} m/s | ω: {self.last_omega:.3f} rad/s"
            )

    def reset_odometry_to_start(self, redraw=True):
        self.last_omega_l = 0.0
        self.last_omega_r = 0.0
        self.closed_leg = 0
        self.leg1_done_triggered = False
        self._reset_metrics_history()
        if hasattr(self, "lbl_wheel_rx"):
            self.lbl_wheel_rx.config(
                text="ω_L: 0.000 rad/s | ω_R: 0.000 rad/s"
            )
        if self.ref_traj:
            p0 = self.ref_traj[0]
            self._set_odom_pose(p0["x"], p0["y"], p0["theta"])
        elif self.raw_points_real:
            x0, y0 = self.raw_points_real[0]
            self._set_odom_pose(x0, y0, 0.0)
        elif self.shape_start:
            self._set_odom_pose(self.shape_start[0], self.shape_start[1], 0.0)
        else:
            self._set_odom_pose(0.0, 0.0, 0.0)
            self.actual_traj_x = []
            self.actual_traj_y = []
        if redraw:
            self.plot_dirty = True

    def on_mpl_press(self, event):
        if event.inaxes != self.ax_xy or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return

        x0, y0 = float(event.xdata), float(event.ydata)

        if self.is_customizing_map:
            self.is_drawing = True
            self._toggle_draft_cell_at(x0, y0, force_mode=None)
            return

        if self._is_point_in_blocked_cell(x0, y0):
            messagebox.showwarning(
                "Vùng cấm vẽ quỹ đạo",
                "Điểm bắt đầu nằm trên ô màu xám (vùng không thể vẽ quỹ đạo)!",
            )
            return

        self.is_running_on_esp32 = False
        self.closed_leg = 0
        self.leg1_done_triggered = False
        self.is_drawing = True
        self.ref_traj = []
        self.is_closed_shape = False
        self._reset_metrics_history()

        if self.shape_mode == "free":
            self.raw_points_real = [(x0, y0)]
            self.shape_start = None
            self.shape_current = None
        else:
            self.raw_points_real = []
            self.shape_start = (x0, y0)
            self.shape_current = (x0, y0)

        self._set_odom_pose(x0, y0, 0.0)
        self.plot_dirty = True

    def on_mpl_motion(self, event):
        if not self.is_drawing or event.inaxes != self.ax_xy:
            return
        if event.xdata is None or event.ydata is None:
            return
        pt = (float(event.xdata), float(event.ydata))

        if self.is_customizing_map:
            self._toggle_draft_cell_at(pt[0], pt[1], force_mode=self._map_paint_mode)
            return

        if self.shape_mode == "free":
            if self._is_point_in_blocked_cell(pt[0], pt[1]):
                self.is_drawing = False
                self._reject_blocked_trajectory(
                    "Nét vẽ đã chạm vào ô màu xám (vùng không thể vẽ quỹ đạo)!"
                )
                return
            if not self.raw_points_real or (
                np.hypot(
                    pt[0] - self.raw_points_real[-1][0],
                    pt[1] - self.raw_points_real[-1][1],
                )
                > 1e-4
            ):
                self.raw_points_real.append(pt)
                self.plot_dirty = True
        else:
            self.shape_current = pt
            self.plot_dirty = True

    def on_mpl_release(self, event):
        if not self.is_drawing or event.button != 1:
            return
        self.is_drawing = False

        if self.is_customizing_map:
            self._map_paint_mode = None
            return

        if (
            event.xdata is not None
            and event.ydata is not None
            and self.shape_mode != "free"
        ):
            self.shape_current = (float(event.xdata), float(event.ydata))

        if self.shape_mode == "free":
            self.auto_apply_golay_and_compute_theta()
        elif self.shape_mode == "circle":
            self._build_closed_circle_no_golay()
        elif self.shape_mode == "square":
            self._build_closed_square_no_golay()

    @staticmethod
    def _wrap_pi(angle: float) -> float:
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    def _fillet_sharp_corners_polyline(
        self, xs: np.ndarray, ys: np.ndarray, radius_m: float, closed: bool = False
    ):
        """Bo tròn các góc rẽ gần 90 độ (65..115 deg) trên đường gấp khúc bằng cung tròn tiếp tuyến."""
        pts = [np.array([float(x), float(y)], dtype=float) for x, y in zip(xs, ys)]
        if len(pts) < 3 or radius_m <= 1e-6:
            return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)

        if closed and np.linalg.norm(pts[-1] - pts[0]) <= 1e-6:
            pts.pop()
        if len(pts) < 3:
            return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)

        out_pts = []
        n = len(pts)

        if not closed:
            out_pts.append(pts[0])

        start_idx = 0 if closed else 1
        end_idx = n if closed else n - 1

        for i in range(start_idx, end_idx):
            p_prev = pts[(i - 1) % n]
            p_curr = pts[i]
            p_next = pts[(i + 1) % n]

            v_in = p_curr - p_prev
            v_out = p_next - p_curr
            len_in = float(np.linalg.norm(v_in))
            len_out = float(np.linalg.norm(v_out))

            if len_in <= 1e-6 or len_out <= 1e-6:
                out_pts.append(p_curr)
                continue

            u_in = v_in / len_in
            u_out = v_out / len_out

            ang_in = float(np.arctan2(u_in[1], u_in[0]))
            ang_out = float(np.arctan2(u_out[1], u_out[0]))
            turn_ang = abs(self._wrap_pi(ang_out - ang_in))

            # Chỉ bo các góc gắt gần 90 độ (~65 deg .. 115 deg)
            if not (np.deg2rad(65.0) <= turn_ang <= np.deg2rad(115.0)):
                out_pts.append(p_curr)
                continue

            phi = max(1e-3, np.pi - turn_ang)
            tan_half = np.tan(0.5 * phi)
            if tan_half <= 1e-6:
                out_pts.append(p_curr)
                continue

            max_trim = 0.45 * min(len_in, len_out)
            r_eff = min(float(radius_m), max_trim * tan_half)
            trim = r_eff / tan_half

            if trim <= 1e-5:
                out_pts.append(p_curr)
                continue

            pt_enter = p_curr - u_in * trim
            pt_exit = p_curr + u_out * trim

            bisector = (-u_in) + u_out
            bis_norm = float(np.linalg.norm(bisector))
            if bis_norm <= 1e-6:
                out_pts.append(p_curr)
                continue
            bis_dir = bisector / bis_norm

            dist_center = np.hypot(r_eff, trim)
            center = p_curr + bis_dir * dist_center

            a_start = float(np.arctan2(pt_enter[1] - center[1], pt_enter[0] - center[0]))
            a_end = float(np.arctan2(pt_exit[1] - center[1], pt_exit[0] - center[0]))
            d_ang = self._wrap_pi(a_end - a_start)

            arc_len = abs(d_ang) * r_eff
            n_arc = max(4, int(np.ceil(arc_len / 0.015)) + 1)
            arc_angles = a_start + d_ang * np.linspace(0.0, 1.0, n_arc)

            out_pts.append(pt_enter)
            for ang in arc_angles[1:-1]:
                out_pts.append(
                    np.array(
                        [center[0] + r_eff * np.cos(ang), center[1] + r_eff * np.sin(ang)],
                        dtype=float,
                    )
                )
            out_pts.append(pt_exit)

        if not closed:
            out_pts.append(pts[-1])
        else:
            out_pts.append(out_pts[0].copy())

        arr = np.asarray(out_pts, dtype=float)
        return arr[:, 0], arr[:, 1]

    def _resample_polyline_by_spacing(
        self, xs: np.ndarray, ys: np.ndarray, closed: bool = False
    ):
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        if len(xs) < 2:
            return []

        if closed and (np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]) > 1e-6):
            xs = np.append(xs, xs[0])
            ys = np.append(ys, ys[0])

        seg_len = np.hypot(np.diff(xs), np.diff(ys))
        s_cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        s_total = float(s_cum[-1])
        if s_total <= 1e-6:
            return []

        s_samples = np.arange(0.0, s_total, REF_SAMPLE_SPACING_M)
        if len(s_samples) == 0:
            s_samples = np.array([0.0])

        x_rs = np.interp(s_samples, s_cum, xs)
        y_rs = np.interp(s_samples, s_cum, ys)

        if closed:
            x_rs = np.append(x_rs, xs[-1])
            y_rs = np.append(y_rs, ys[-1])
        elif s_total - s_samples[-1] > 0.02:
            x_rs = np.append(x_rs, xs[-1])
            y_rs = np.append(y_rs, ys[-1])

        dx = np.gradient(x_rs)
        dy = np.gradient(y_rs)
        theta_rs = np.arctan2(dy, dx)

        return [
            {
                "x": round(float(x), 5),
                "y": round(float(y), 5),
                "theta": round(float(th), 5),
            }
            for x, y, th in zip(x_rs, y_rs, theta_rs)
        ]

    def _find_nearest_traj_index(self, target_x: float, target_y: float) -> int:
        if not self.ref_traj:
            return 0
        best_i = 0
        best_d2 = float("inf")
        for i, p in enumerate(self.ref_traj):
            d2 = (p["x"] - target_x) ** 2 + (p["y"] - target_y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
        return best_i

    def _build_closed_circle_no_golay(self):
        """Tạo quỹ đạo đường tròn khép kín từ đoạn đường kính P0->P1, KHÔNG qua Golay."""
        if not self.shape_start or not self.shape_current:
            return
        x0, y0 = self.shape_start
        x1, y1 = self.shape_current
        diam = float(np.hypot(x1 - x0, y1 - y0))
        if diam < 1e-3:
            self._reject_blocked_trajectory("Đường kính đường tròn quá nhỏ.")
            return

        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        radius = 0.5 * diam
        alpha0 = float(np.arctan2(y0 - cy, x0 - cx))

        alphas = np.linspace(alpha0, alpha0 + 2.0 * np.pi, 361, endpoint=True)
        xs = cx + radius * np.cos(alphas)
        ys = cy + radius * np.sin(alphas)
        if self._polyline_hits_blocked_cell(xs, ys):
            self._reject_blocked_trajectory(
                "Quỹ đạo đường tròn đi qua ô màu xám (vùng không thể vẽ quỹ đạo)!"
            )
            return

        thetas = np.arctan2(np.cos(alphas), -np.sin(alphas))

        seg_len = np.hypot(np.diff(xs), np.diff(ys))
        s_cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        s_total = float(s_cum[-1])
        if s_total <= 1e-6:
            return

        s_samples = np.arange(0.0, s_total, REF_SAMPLE_SPACING_M)
        if len(s_samples) == 0:
            s_samples = np.array([0.0])

        x_rs = np.interp(s_samples, s_cum, xs)
        y_rs = np.interp(s_samples, s_cum, ys)
        th_rs = np.interp(s_samples, s_cum, thetas)

        traj = [
            {
                "x": round(float(x), 5),
                "y": round(float(y), 5),
                "theta": round(float(th), 5),
            }
            for x, y, th in zip(x_rs, y_rs, th_rs)
        ]
        traj.append(
            {
                "x": round(float(x0), 5),
                "y": round(float(y0), 5),
                "theta": traj[0]["theta"],
            }
        )

        self.ref_traj = traj
        self.is_closed_shape = True
        self.mid_idx = max(
            1, min(len(traj) - 2, self._find_nearest_traj_index(x1, y1))
        )
        self._set_odom_pose(
            self.ref_traj[0]["x"], self.ref_traj[0]["y"], self.ref_traj[0]["theta"]
        )
        self.plot_dirty = True

    def _build_closed_square_no_golay(self):
        """Tạo quỹ đạo hình vuông khép kín từ đường chéo P0->P2, bo góc 90 độ, KHÔNG qua Golay."""
        if not self.shape_start or not self.shape_current:
            return
        x0, y0 = self.shape_start
        x2, y2 = self.shape_current
        dx = x2 - x0
        dy = y2 - y0
        diag = float(np.hypot(dx, dy))
        if diag < 1e-3:
            self._reject_blocked_trajectory("Đường chéo hình vuông quá nhỏ.")
            return

        try:
            _, _, _, fillet_r, _, _ = self._read_map_and_filter_params()
        except ValueError:
            fillet_r = 0.10

        cx = 0.5 * (x0 + x2)
        cy = 0.5 * (y0 + y2)
        ux = 0.5 * dx
        uy = 0.5 * dy

        p0 = (x0, y0)
        p1 = (cx - uy, cy + ux)
        p2 = (x2, y2)
        p3 = (cx + uy, cy - ux)

        side_len = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        r_safe = min(float(fillet_r), 0.45 * side_len)

        corners = [p0, p1, p2, p3, p0]
        dense_x = []
        dense_y = []
        for i in range(4):
            a = corners[i]
            b = corners[i + 1]
            seg_len = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            n_sub = max(2, int(np.ceil(seg_len / 0.01)) + 1)
            dense_x.extend(np.linspace(a[0], b[0], n_sub)[:-1].tolist())
            dense_y.extend(np.linspace(a[1], b[1], n_sub)[:-1].tolist())
        dense_x.append(float(p0[0]))
        dense_y.append(float(p0[1]))

        corner_list = [
            np.array(p0, dtype=float),
            np.array(p1, dtype=float),
            np.array(p2, dtype=float),
            np.array(p3, dtype=float),
        ]
        fx = []
        fy = []
        if r_safe > 1e-5:
            for i in range(4):
                p_prev = corner_list[(i - 1) % 4]
                p_curr = corner_list[i]
                p_next = corner_list[(i + 1) % 4]

                v_in = p_curr - p_prev
                v_out = p_next - p_curr
                len_in = float(np.linalg.norm(v_in))
                len_out = float(np.linalg.norm(v_out))
                if len_in <= 1e-6 or len_out <= 1e-6:
                    continue

                u_in = v_in / len_in
                u_out = v_out / len_out
                trim = min(r_safe, 0.45 * min(len_in, len_out))

                pt_enter = p_curr - u_in * trim
                pt_exit = p_curr + u_out * trim

                bis = (-u_in) + u_out
                bis_norm = float(np.linalg.norm(bis))
                if bis_norm <= 1e-6:
                    continue
                bis_dir = bis / bis_norm
                center = p_curr + bis_dir * (r_safe * np.sqrt(2.0))

                a_start = float(np.arctan2(pt_enter[1] - center[1], pt_enter[0] - center[0]))
                a_end = float(np.arctan2(pt_exit[1] - center[1], pt_exit[0] - center[0]))
                d_ang = self._wrap_pi(a_end - a_start)

                prev_end = np.array([fx[-1], fy[-1]], dtype=float) if fx else pt_enter
                n_line = max(2, int(np.ceil(np.linalg.norm(pt_enter - prev_end) / 0.015)) + 1)
                if fx:
                    fx.extend(np.linspace(prev_end[0], pt_enter[0], n_line)[1:].tolist())
                    fy.extend(np.linspace(prev_end[1], pt_enter[1], n_line)[1:].tolist())
                else:
                    fx.append(float(pt_enter[0]))
                    fy.append(float(pt_enter[1]))

                arc_len = abs(d_ang) * r_safe
                n_arc = max(5, int(np.ceil(arc_len / 0.015)) + 1)
                angs = a_start + d_ang * np.linspace(0.0, 1.0, n_arc)
                for ang in angs[1:]:
                    fx.append(float(center[0] + r_safe * np.cos(ang)))
                    fy.append(float(center[1] + r_safe * np.sin(ang)))

            if fx and fy:
                p_first = np.array([fx[0], fy[0]], dtype=float)
                p_last = np.array([fx[-1], fy[-1]], dtype=float)
                n_close = max(2, int(np.ceil(np.linalg.norm(p_first - p_last) / 0.015)) + 1)
                fx.extend(np.linspace(p_last[0], p_first[0], n_close)[1:].tolist())
                fy.extend(np.linspace(p_last[1], p_first[1], n_close)[1:].tolist())
                xs_use = np.asarray(fx, dtype=float)
                ys_use = np.asarray(fy, dtype=float)
            else:
                xs_use = np.asarray(dense_x, dtype=float)
                ys_use = np.asarray(dense_y, dtype=float)
        else:
            xs_use = np.asarray(dense_x, dtype=float)
            ys_use = np.asarray(dense_y, dtype=float)

        if self._polyline_hits_blocked_cell(xs_use, ys_use):
            self._reject_blocked_trajectory(
                "Quỹ đạo hình vuông đi qua ô màu xám (vùng không thể vẽ quỹ đạo)!"
            )
            return

        traj = self._resample_polyline_by_spacing(xs_use, ys_use, closed=True)
        if not traj:
            return

        self.ref_traj = traj
        self.is_closed_shape = True
        self.mid_idx = max(
            1, min(len(traj) - 2, self._find_nearest_traj_index(x2, y2))
        )
        self._set_odom_pose(
            self.ref_traj[0]["x"], self.ref_traj[0]["y"], self.ref_traj[0]["theta"]
        )
        self.plot_dirty = True

    def auto_apply_golay_and_compute_theta(self):
        """Áp dụng Savitzky-Golay cho nét vẽ tự do, sau đó bo góc gắt gần 90 độ nếu có."""
        if len(self.raw_points_real) < 3:
            return

        try:
            _, _, _, fillet_r, poly_k, win_len = self._read_map_and_filter_params()
        except ValueError as e:
            messagebox.showerror("Lỗi tham số lọc", str(e))
            return

        arr = np.array(self.raw_points_real)
        x_raw = arr[:, 0]
        y_raw = arr[:, 1]

        if self._polyline_hits_blocked_cell(x_raw, y_raw):
            self._reject_blocked_trajectory(
                "Nét vẽ tự do đi qua ô màu xám (vùng không thể vẽ quỹ đạo)!"
            )
            return

        if len(x_raw) < win_len:
            t_old = np.linspace(0.0, 1.0, len(x_raw))
            t_new = np.linspace(0.0, 1.0, win_len)
            x_raw = np.interp(t_new, t_old, x_raw)
            y_raw = np.interp(t_new, t_old, y_raw)

        x_smooth = savgol_filter(x_raw, window_length=win_len, polyorder=poly_k)
        y_smooth = savgol_filter(y_raw, window_length=win_len, polyorder=poly_k)

        x_filleted, y_filleted = self._fillet_sharp_corners_polyline(
            x_smooth, y_smooth, radius_m=fillet_r, closed=False
        )

        if self._polyline_hits_blocked_cell(x_filleted, y_filleted):
            self._reject_blocked_trajectory(
                "Quỹ đạo sau lọc/bo góc chạm vào ô màu xám (vùng không thể vẽ quỹ đạo)!"
            )
            return

        self.ref_traj = self._resample_polyline_by_spacing(
            x_filleted, y_filleted, closed=False
        )
        if self._trajectory_hits_blocked_cell(self.ref_traj):
            self._reject_blocked_trajectory(
                "Quỹ đạo tham chiếu đi qua ô màu xám (vùng không thể vẽ quỹ đạo)!"
            )
            return

        self.is_closed_shape = False
        self.mid_idx = 0
        if not self.ref_traj:
            return

        p0 = self.ref_traj[0]
        self._set_odom_pose(p0["x"], p0["y"], p0["theta"])
        self.plot_dirty = True

    # ==================== TÍNH CTE, MEAN CTE, RMSE CTE & ODOMETRY ====================
    def _compute_current_cte(self, x: float, y: float) -> float:
        if len(self.ref_traj) == 0:
            return 0.0
        if len(self.ref_traj) == 1:
            return float(
                np.hypot(x - self.ref_traj[0]["x"], y - self.ref_traj[0]["y"])
            )

        min_dist = float("inf")
        for i in range(len(self.ref_traj) - 1):
            ax, ay = self.ref_traj[i]["x"], self.ref_traj[i]["y"]
            bx, by = self.ref_traj[i + 1]["x"], self.ref_traj[i + 1]["y"]
            abx, aby = bx - ax, by - ay
            ab_len_sq = abx * abx + aby * aby
            if ab_len_sq <= 1e-12:
                d = np.hypot(x - ax, y - ay)
            else:
                t = ((x - ax) * abx + (y - ay) * aby) / ab_len_sq
                t = max(0.0, min(1.0, t))
                proj_x = ax + t * abx
                proj_y = ay + t * aby
                d = np.hypot(x - proj_x, y - proj_y)
            if d < min_dist:
                min_dist = d
        return float(min_dist)

    def _send_trajectory_segment(self, points_segment, status_text: str):
        total = len(points_segment)
        for start_i in range(0, total, BATCH_SIZE):
            chunk = points_segment[start_i : start_i + BATCH_SIZE]
            self._send_raw_line(json.dumps({"type": "traj_batch", "points": chunk}))
        self._send_raw_line(json.dumps({"type": "start"}))
        self.lbl_stream_status.config(text=status_text, foreground="green")

    def _advance_closed_shape_to_leg2(self):
        if self.leg1_done_triggered or self.closed_leg != 1 or not self.is_connected:
            return
        self.leg1_done_triggered = True
        self.closed_leg = 2
        rem_points = self.ref_traj[self.mid_idx :]
        if len(rem_points) < 2:
            rem_points = [self.ref_traj[self.mid_idx], self.ref_traj[-1]]
        try:
            self._send_trajectory_segment(
                rem_points,
                f"Trạng thái: Chặng 2/2 -> về điểm đầu ({len(rem_points)} mẫu)",
            )
        except Exception as e:
            self.append_log("SYS", f"Lỗi gửi chặng 2: {e}")

    def update_odometry_from_wheel_speeds(self, omega_l: float, omega_r: float):
        try:
            r = float(self.robot_entries["r"].get().strip())
            l_half = float(self.robot_entries["L"].get().strip())
            ts = float(self.robot_entries["Ts"].get().strip())
        except ValueError:
            return

        if abs(l_half) < 1e-9 or ts <= 0:
            return

        if not self.actual_traj_x:
            self.actual_traj_x.append(float(self.odom_x))
            self.actual_traj_y.append(float(self.odom_y))

        self.last_omega_l = omega_l
        self.last_omega_r = omega_r

        v = r * (omega_r + omega_l) / 2.0
        omega = r * (omega_r - omega_l) / (2.0 * l_half)

        theta_mid = self.odom_theta + 0.5 * omega * ts
        self.odom_x = self.odom_x + v * ts * np.cos(theta_mid)
        self.odom_y = self.odom_y + v * ts * np.sin(theta_mid)
        self.odom_theta = self.odom_theta + omega * ts
        self.last_v = float(v)
        self.last_omega = float(omega)

        self.actual_traj_x.append(float(self.odom_x))
        self.actual_traj_y.append(float(self.odom_y))

        now_s = time.monotonic()
        if self.t_start is None:
            self.t_start = now_s
        t_rel = now_s - self.t_start

        cte_val = self._compute_current_cte(self.odom_x, self.odom_y)
        self.time_hist.append(t_rel)
        self.wl_hist.append(float(omega_l))
        self.wr_hist.append(float(omega_r))
        self.cte_hist.append(cte_val)

        cte_arr = np.asarray(self.cte_hist, dtype=float)
        self.cur_cte = cte_val
        self.mean_cte = float(np.mean(cte_arr))
        self.rmse_cte = float(np.sqrt(np.mean(cte_arr ** 2)))

        self.lbl_wheel_rx.config(
            text=f"ω_L: {omega_l:.3f} rad/s | ω_R: {omega_r:.3f} rad/s"
        )
        self.lbl_odom_info.config(
            text=f"x: {self.odom_x:.3f} m | y: {self.odom_y:.3f} m | θ: {self.odom_theta:.3f} rad\n"
            f"v: {self.last_v:.3f} m/s | ω: {self.last_omega:.3f} rad/s"
        )
        self.lbl_cur_cte.config(text=f"{self.cur_cte:.4f}")
        self.lbl_mean_cte.config(text=f"{self.mean_cte:.4f}")
        self.lbl_rmse_cte.config(text=f"{self.rmse_cte:.4f}")

        if self.is_running_on_esp32 and self.ref_traj:
            if self.is_closed_shape and self.closed_leg == 1:
                mid_pt = self.ref_traj[self.mid_idx]
                dist_mid = np.hypot(
                    mid_pt["x"] - self.odom_x, mid_pt["y"] - self.odom_y
                )
                if dist_mid < 0.10:
                    self._advance_closed_shape_to_leg2()
            else:
                goal = self.ref_traj[-1]
                dist_goal = np.hypot(
                    goal["x"] - self.odom_x, goal["y"] - self.odom_y
                )
                if dist_goal < 0.10 and abs(omega_l) < 0.05 and abs(omega_r) < 0.05:
                    self.is_running_on_esp32 = False
                    self.closed_leg = 0
                    self.lbl_stream_status.config(
                        text=f"Trạng thái: Đã tới đích (<0.10m, d={dist_goal:.3f}m)",
                        foreground="green",
                    )

        self.plot_dirty = True

    def toggle_tcp_connection(self):
        if not self.is_connected:
            ip = self.entry_ip.get().strip()
            try:
                port = int(self.entry_port.get().strip())
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(3.0)
                sock.connect((ip, port))
                sock.settimeout(0.05)
            except Exception as e:
                messagebox.showerror(
                    "Lỗi kết nối TCP",
                    f"Không thể kết nối tới {ip}:{port}\nChi tiết: {e}",
                )
                return

            self.tcp_socket = sock
            self.is_connected = True
            self.btn_connect.config(text="Ngắt kết nối")
            self.lbl_tcp_status.config(
                text=f"● Đã kết nối ({ip}:{port})", foreground="green"
            )
            self.append_log("SYS", f"Đã kết nối tới ESP32 tại {ip}:{port}")

            self.rx_stop_event.clear()
            self.rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
            self.rx_thread.start()
        else:
            self.stop_and_send_stop()
            self._disconnect_tcp()

    def _rx_loop(self):
        buffer = ""
        while not self.rx_stop_event.is_set() and self.is_connected:
            sock = self.tcp_socket
            if sock is None:
                break
            try:
                data = sock.recv(1024)
                if not data:
                    self.root.after(0, self._handle_remote_disconnect)
                    break
                buffer += data.decode("utf-8", errors="ignore")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if line:
                        self._parse_rx_line(line)
            except socket.timeout:
                continue
            except OSError:
                break
            except Exception as e:
                self.append_log("SYS", f"Lỗi đọc TCP: {e}")
                break

    def _parse_rx_line(self, line: str):
        self.append_log("RX", line)
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return

        wl_raw = msg.get("omega_L", msg.get("wl"))
        wr_raw = msg.get("omega_R", msg.get("wr"))

        if wl_raw is not None and wr_raw is not None:
            try:
                omega_l = float(wl_raw)
                omega_r = float(wr_raw)
                self.root.after(
                    0,
                    lambda wl=omega_l, wr=omega_r: self.update_odometry_from_wheel_speeds(
                        wl, wr
                    ),
                )
            except (TypeError, ValueError):
                pass

    def _handle_remote_disconnect(self):
        if self.is_connected:
            self.append_log("SYS", "ESP32 đã ngắt kết nối.")
            self.is_running_on_esp32 = False
            self.closed_leg = 0
            self.plot_dirty = True
            self._disconnect_tcp()

    def _disconnect_tcp(self):
        self.rx_stop_event.set()
        if self.tcp_socket:
            try:
                self.tcp_socket.close()
            except OSError:
                pass
            self.tcp_socket = None
        self.is_connected = False
        self.btn_connect.config(text="Kết nối TCP")
        self.lbl_tcp_status.config(text="● Chưa kết nối", foreground="red")
        self.append_log("SYS", "Đã ngắt kết nối TCP.")

    def _collect_parameters(self):
        robot_params = {
            k: float(ent.get().strip()) for k, ent in self.robot_entries.items()
        }
        pid_left = {}
        pid_right = {}
        for param_name, (ent_l, ent_r) in self.pid_entries.items():
            pid_left[param_name] = float(ent_l.get().strip())
            pid_right[param_name] = float(ent_r.get().strip())

        cols, rows, cell_size, fillet_r, poly_k, win_len = (
            self._read_map_and_filter_params()
        )
        map_params = {
            "cols": cols,
            "rows": rows,
            "cell_size_m": cell_size,
            "fillet_radius_m": fillet_r,
            "poly_k": poly_k,
            "win_len": win_len,
            "sample_spacing_m": REF_SAMPLE_SPACING_M,
            "shape_mode": self.shape_mode,
            "golay_applied": self.shape_mode == "free",
            "blocked_cells": [[int(c), int(r)] for c, r in sorted(self.blocked_cells)],
        }
        return map_params, robot_params, pid_left, pid_right

    def _send_raw_line(self, payload_str: str):
        if not self.is_connected or self.tcp_socket is None:
            raise ConnectionError("Chưa kết nối TCP tới ESP32.")
        msg = payload_str.strip() + "\n"
        self.tcp_socket.sendall(msg.encode("utf-8"))
        self.append_log("TX", payload_str.strip())

    def start_on_esp32(self):
        if self.is_customizing_map:
            messagebox.showwarning(
                "Đang custom bản đồ",
                "Vui lòng bấm 'OK (Lưu bản đồ)' để hoàn tất chỉnh sửa bản đồ trước khi Bắt đầu!",
            )
            return

        if not self.is_connected or self.tcp_socket is None:
            messagebox.showwarning(
                "Chưa kết nối TCP",
                "Vui lòng kết nối TCP tới ESP32 trước khi bấm Bắt đầu!",
            )
            return

        if not self.ref_traj:
            messagebox.showwarning(
                "Chưa có quỹ đạo",
                "Vui lòng vẽ quỹ đạo trên biểu đồ trước khi bấm Bắt đầu!",
            )
            return

        if self._trajectory_hits_blocked_cell(self.ref_traj):
            messagebox.showwarning(
                "Quỹ đạo chạm vùng cấm",
                "Quỹ đạo hiện tại đang đi qua ô màu xám (vùng không thể vẽ quỹ đạo)!",
            )
            return

        try:
            map_params, robot_params, pid_left, pid_right = (
                self._collect_parameters()
            )
            ts = float(robot_params["Ts"])
            if ts <= 0:
                raise ValueError("Chu kỳ Ts phải lớn hơn 0.")
        except ValueError as e:
            messagebox.showerror(
                "Lỗi thông số", f"Vui lòng kiểm tra lại giá trị số nhập vào:\n{e}"
            )
            return

        self.plot_interval_ms = max(20, int(round(ts * 1000)))

        p0 = self.ref_traj[0]
        self._reset_metrics_history()
        self._set_odom_pose(p0["x"], p0["y"], p0["theta"])
        self.leg1_done_triggered = False
        self.plot_dirty = True

        params_payload = {
            "type": "params",
            "map": map_params,
            "robot_pure_pursuit": robot_params,
            "pid_feedforward": {
                "left": pid_left,
                "right": pid_right,
            },
        }
        init_pose_payload = {
            "type": "init_pose",
            "x": p0["x"],
            "y": p0["y"],
            "theta": p0["theta"],
        }

        try:
            self._send_raw_line(json.dumps(params_payload))
            self._send_raw_line(json.dumps(init_pose_payload))

            if self.is_closed_shape and len(self.ref_traj) > 2:
                self.closed_leg = 1
                leg1_points = self.ref_traj[: self.mid_idx + 1]
                self._send_trajectory_segment(
                    leg1_points,
                    f"Trạng thái: Chặng 1/2 -> điểm giữa ({len(leg1_points)} mẫu)",
                )
            else:
                self.closed_leg = 0
                self._send_trajectory_segment(
                    self.ref_traj,
                    f"Trạng thái: Đang chạy ({len(self.ref_traj)} mẫu, dt={ts:.3f}s)",
                )
        except Exception as e:
            messagebox.showerror("Lỗi gửi TCP", f"Gửi quỹ đạo thất bại:\n{e}")
            self._disconnect_tcp()
            return

        self.is_running_on_esp32 = True

    def stop_and_send_stop(self):
        self.is_running_on_esp32 = False
        self.closed_leg = 0
        self.leg1_done_triggered = True
        self.plot_dirty = True
        self.lbl_stream_status.config(
            text="Trạng thái: Đã dừng (STOP)", foreground="red"
        )
        if self.is_connected and self.tcp_socket is not None:
            try:
                self._send_raw_line(json.dumps({"type": "stop"}))
            except Exception as e:
                self.append_log("SYS", f"Lỗi gửi lệnh STOP: {e}")

    def on_close(self):
        if self.plot_timer_id is not None:
            try:
                self.root.after_cancel(self.plot_timer_id)
            except Exception:
                pass
            self.plot_timer_id = None
        self.is_running_on_esp32 = False
        self.closed_leg = 0
        self._disconnect_tcp()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = TrajectoryOdometryApp(root)
    root.mainloop()