import json
import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import mss


class YOLODetectorApp:
    CONFIG_FILE = "yolo_detector_config.json"

    def __init__(self, root):
        self.root = root
        self.root.title("Ultralytics YOLO 目标检测工具")
        self.root.geometry("700x650")
        self.root.resizable(False, False)

        # 变量（先设置默认值）
        self.input_file = tk.StringVar()
        self.save_dir = tk.StringVar(value=os.getcwd())
        self.model_path = tk.StringVar(value="yolo11n.pt")
        self.conf_thresh = tk.DoubleVar(value=0.25)
        self.iou_thresh = tk.DoubleVar(value=0.7)
        self.classes_str = tk.StringVar()
        self.gpu_enabled = tk.BooleanVar(value=False)
        self.save_crops = tk.BooleanVar(value=False)
        self.save_yolo_txt = tk.BooleanVar(value=False)
        self.screen_fps = tk.DoubleVar(value=15.0)  # 屏幕检测 FPS

        # 加载保存的配置
        self.load_config()

        # 创建界面
        self.create_widgets()
        # 日志区域
        self.log_text = scrolledtext.ScrolledText(self.root, height=15, width=80, state='normal')
        self.log_text.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        # 底部按钮
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=5)
        self.start_btn = tk.Button(btn_frame, text="开始处理", command=self.start_processing, bg="#4CAF50", fg="white",
                  font=("Arial", 12, "bold"), padx=20)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        self.stop_btn = tk.Button(btn_frame, text="终止处理", command=self.stop_processing, bg="#f44336", fg="white",
                  font=("Arial", 12, "bold"), padx=20, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        self.screen_btn = tk.Button(btn_frame, text="屏幕检测", command=self.toggle_screen_detection, bg="#2196F3", fg="white",
                  font=("Arial", 12, "bold"), padx=20)
        self.screen_btn.pack(side=tk.LEFT, padx=5)
        # 右键点击设置 FPS
        self.screen_btn.bind("<Button-3>", self.show_fps_dialog)
        tk.Button(btn_frame, text="软件使用说明", command=self.show_help).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="清空日志", command=self.clear_log, bg="#9E9E9E", fg="white").pack(side=tk.LEFT, padx=5)

        # 终止标志
        self.stop_flag = threading.Event()
        
        # 屏幕检测相关
        self.screen_detection_active = False
        self.screen_detection_thread = None
        self.overlay_window = None  # 叠加层窗口
        self.overlay_items = []      # Canvas 对象池 (rect, bg, text)
        self._overlay_pending = False  # 防止UI回调堆积

        self.log("就绪，请设置参数后点击「开始处理」")

    def create_widgets(self):
        main_frame = tk.Frame(self.root)
        main_frame.pack(padx=10, pady=10, fill=tk.X)

        # 行1: 选择文件
        row1 = tk.Frame(main_frame)
        row1.pack(fill=tk.X, pady=5)
        tk.Label(row1, text="待处理文件:", width=12, anchor='e').pack(side=tk.LEFT)
        tk.Entry(row1, textvariable=self.input_file, width=50).pack(side=tk.LEFT, padx=5)
        tk.Button(row1, text="浏览", command=self.select_input_file).pack(side=tk.LEFT)

        # 行2: 保存位置
        row2 = tk.Frame(main_frame)
        row2.pack(fill=tk.X, pady=5)
        tk.Label(row2, text="保存位置:", width=12, anchor='e').pack(side=tk.LEFT)
        tk.Entry(row2, textvariable=self.save_dir, width=50).pack(side=tk.LEFT, padx=5)
        tk.Button(row2, text="浏览", command=self.select_save_dir).pack(side=tk.LEFT)

        # 行3: 模型路径
        row3 = tk.Frame(main_frame)
        row3.pack(fill=tk.X, pady=5)
        tk.Label(row3, text="模型:", width=12, anchor='e').pack(side=tk.LEFT)
        tk.Entry(row3, textvariable=self.model_path, width=50).pack(side=tk.LEFT, padx=5)
        tk.Button(row3, text="浏览", command=self.select_model).pack(side=tk.LEFT)

        # 行4: 置信度阈值 + IoU阈值
        row4 = tk.Frame(main_frame)
        row4.pack(fill=tk.X, pady=5)
        tk.Label(row4, text="置信度阈值:", width=12, anchor='e').pack(side=tk.LEFT)
        tk.Scale(row4, from_=0.0, to=1.0, resolution=0.01, orient=tk.HORIZONTAL,
                 variable=self.conf_thresh, length=150).pack(side=tk.LEFT, padx=5)
        self.conf_thresh_label = tk.StringVar(value="0.25")
        tk.Label(row4, textvariable=self.conf_thresh_label, width=5).pack(side=tk.LEFT)
        self.conf_thresh.trace('w', lambda *args: self.conf_thresh_label.set(f"{self.conf_thresh.get():.2f}"))

        tk.Label(row4, text="IoU阈值:", width=8, anchor='e').pack(side=tk.LEFT, padx=(20,0))
        tk.Scale(row4, from_=0.0, to=1.0, resolution=0.01, orient=tk.HORIZONTAL,
                 variable=self.iou_thresh, length=150).pack(side=tk.LEFT, padx=5)
        self.iou_thresh_label = tk.StringVar(value="0.70")
        tk.Label(row4, textvariable=self.iou_thresh_label, width=5).pack(side=tk.LEFT)
        self.iou_thresh.trace('w', lambda *args: self.iou_thresh_label.set(f"{self.iou_thresh.get():.2f}"))

        # 行5: 指定类别
        row5 = tk.Frame(main_frame)
        row5.pack(fill=tk.X, pady=5)
        tk.Label(row5, text="指定类别:", width=12, anchor='e').pack(side=tk.LEFT)
        tk.Entry(row5, textvariable=self.classes_str, width=30).pack(side=tk.LEFT, padx=5)
        tk.Label(row5, text="(留空全部，逗号分隔，例如: 0,1,2)").pack(side=tk.LEFT)

        # 行6: 复选框
        row6 = tk.Frame(main_frame)
        row6.pack(fill=tk.X, pady=5)
        self.gpu_check = tk.Checkbutton(row6, text="GPU加速", variable=self.gpu_enabled, command=self.check_gpu)
        self.gpu_check.pack(side=tk.LEFT, padx=10)
        tk.Checkbutton(row6, text="保存裁剪后目标", variable=self.save_crops).pack(side=tk.LEFT, padx=10)
        tk.Checkbutton(row6, text="YOLO格式结果", variable=self.save_yolo_txt).pack(side=tk.LEFT, padx=10)

        # GPU状态显示
        self.gpu_status_label = tk.Label(row6, text="", fg="gray")
        self.gpu_status_label.pack(side=tk.LEFT, padx=10)
        self.check_gpu()  # 初始检测

    def check_gpu(self):
        """检测CUDA是否可用，并更新GPU复选框状态"""
        if torch.cuda.is_available():
            self.gpu_status_label.config(text=f"✓ CUDA可用 (设备: {torch.cuda.get_device_name(0)})", fg="green")
            self.gpu_enabled.set(True)
        else:
            self.gpu_status_label.config(text="✗ CUDA不可用，将使用CPU", fg="red")
            self.gpu_enabled.set(False)
            self.gpu_check.config(state=tk.DISABLED)

    @staticmethod
    def clean_path(path):
        """清理路径，去除首尾引号和空格"""
        if path:
            path = path.strip().strip('"').strip("'")
        return path

    def select_input_file(self):
        file_path = filedialog.askopenfilename(
            title="选择图像或视频文件",
            filetypes=[("Media files", "*.jpg *.jpeg *.png *.bmp *.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")]
        )
        if file_path:
            self.input_file.set(self.clean_path(file_path))

    def select_save_dir(self):
        dir_path = filedialog.askdirectory(title="选择保存目录")
        if dir_path:
            self.save_dir.set(self.clean_path(dir_path))

    def select_model(self):
        model_path = filedialog.askopenfilename(
            title="选择YOLO模型文件 (.pt)",
            filetypes=[("PyTorch model", "*.pt"), ("All files", "*.*")]
        )
        if model_path:
            self.model_path.set(self.clean_path(model_path))

    def load_config(self):
        """从配置文件加载设置"""
        if os.path.exists(self.CONFIG_FILE):
            try:
                with open(self.CONFIG_FILE, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                
                # 应用配置（只应用存在的键）
                if 'save_dir' in config and os.path.isdir(config['save_dir']):
                    self.save_dir.set(config['save_dir'])
                if 'model_path' in config:
                    self.model_path.set(config['model_path'])
                if 'conf_thresh' in config:
                    self.conf_thresh.set(config['conf_thresh'])
                if 'iou_thresh' in config:
                    self.iou_thresh.set(config['iou_thresh'])
                if 'classes_str' in config:
                    self.classes_str.set(config['classes_str'])
                if 'gpu_enabled' in config:
                    self.gpu_enabled.set(config['gpu_enabled'])
                if 'save_crops' in config:
                    self.save_crops.set(config['save_crops'])
                if 'save_yolo_txt' in config:
                    self.save_yolo_txt.set(config['save_yolo_txt'])
                if 'screen_fps' in config:
                    self.screen_fps.set(config['screen_fps'])
            except (json.JSONDecodeError, KeyError, TypeError, IOError):
                pass

    def save_config(self):
        """保存设置到配置文件"""
        config = {
            'save_dir': self.save_dir.get(),
            'model_path': self.model_path.get(),
            'conf_thresh': self.conf_thresh.get(),
            'iou_thresh': self.iou_thresh.get(),
            'classes_str': self.classes_str.get(),
            'gpu_enabled': self.gpu_enabled.get(),
            'save_crops': self.save_crops.get(),
            'save_yolo_txt': self.save_yolo_txt.get(),
            'screen_fps': self.screen_fps.get(),
        }
        try:
            with open(self.CONFIG_FILE, 'w', encoding='utf-8') as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
        except (IOError, TypeError):
            pass

    def log(self, msg):
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()

    def log_replace(self, msg):
        """刷新模式日志：替换最后一行"""
        # 获取最后一行的起始位置
        last_line_start = self.log_text.index("end-2c linestart")
        last_line_end = self.log_text.index("end-1c")
        # 删除最后一行
        self.log_text.delete(last_line_start, last_line_end)
        # 插入新内容
        self.log_text.insert(tk.END, msg)
        self.log_text.see(tk.END)
        self.root.update_idletasks()

    def clear_log(self):
        """清空日志区域"""
        self.log_text.delete(1.0, tk.END)
        self.log("日志已清空")

    def show_help(self):
        help_text = """使用说明：
1. 选择待处理的图片或视频文件。
2. 选择结果保存位置。
3. 选择YOLO模型文件（.pt），若留空则使用默认yolo11n.pt（自动下载）。
4. 调整置信度阈值和IoU阈值。
5. 可选：指定只检测哪些类别（例如0,1,2），留空检测全部。
6. 可选：勾选GPU加速（需要CUDA环境）。
7. 可选：保存裁剪后目标（每个检测框单独保存为图片）。
8. 可选：保存YOLO格式标注文件（每张图片对应一个txt，格式：class x_center y_center width height）。
9. 点击“开始处理”，等待完成。

注意：
- 处理视频时，裁剪目标会按帧保存，可能产生大量文件，请谨慎使用。
- YOLO标注文件使用归一化坐标，与模型训练格式一致。
- 结果自动保存在您指定的目录中，文件命名保持原文件名。
        """
        messagebox.showinfo("软件使用说明", help_text)

    def start_processing(self):
        # 检查输入
        if not self.input_file.get():
            messagebox.showerror("错误", "请先选择待处理文件")
            return
        if not os.path.exists(self.input_file.get()):
            messagebox.showerror("错误", "输入文件不存在")
            return
        if not self.model_path.get():
            messagebox.showerror("错误", "请选择模型文件")
            return
        if not os.path.exists(self.model_path.get()):
            # 可能是默认模型yolo11n.pt，尝试下载
            if self.model_path.get() == "yolo11n.pt":
                self.log("默认模型 yolo11n.pt 不存在，将自动下载...")
            else:
                messagebox.showerror("错误", "模型文件不存在")
                return

        # 重置终止标志
        self.stop_flag.clear()
        # 更新按钮状态
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        # 启动新线程，避免界面卡死
        self.process_thread = threading.Thread(target=self.process, daemon=True)
        self.process_thread.start()

    def stop_processing(self):
        """终止处理"""
        self.stop_flag.set()
        self.log("正在终止处理...")
        self.stop_btn.config(state=tk.DISABLED)

    def toggle_screen_detection(self):
        """切换屏幕检测状态"""
        if self.screen_detection_active:
            self.stop_screen_detection()
        else:
            self.start_screen_detection()

    def show_fps_dialog(self, event=None):
        """右键弹出 FPS 设置对话框"""
        dialog = tk.Toplevel(self.root)
        dialog.title("设置屏幕检测速度")
        dialog.geometry("300x120")
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        tk.Label(dialog, text="每秒检测次数 (FPS):").pack(pady=5)
        fps_entry = tk.Entry(dialog)
        fps_entry.insert(0, str(self.screen_fps.get()))
        fps_entry.pack(pady=5)

        def confirm():
            try:
                fps = float(fps_entry.get())
                if fps <= 0:
                    raise ValueError
                self.screen_fps.set(fps)
                self.save_config()
                self.log(f"屏幕检测速度已设置为: {fps:.1f} FPS")
                dialog.destroy()
            except ValueError:
                messagebox.showerror("错误", "请输入有效的正数")

        btn_frame = tk.Frame(dialog)
        btn_frame.pack(pady=10)
        tk.Button(btn_frame, text="确定", command=confirm).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="取消", command=dialog.destroy).pack(side=tk.LEFT, padx=5)

    def start_screen_detection(self):
        """开始屏幕实时检测"""
        if not self.model_path.get():
            messagebox.showerror("错误", "请先选择模型文件")
            return
        if not os.path.exists(self.model_path.get()):
            messagebox.showerror("错误", "模型文件不存在")
            return
        
        # 防止重复启动
        if self.screen_detection_active:
            self.log("屏幕检测已在运行中")
            return
        
        self.screen_detection_active = True
        self.screen_btn.config(text="停止检测", bg="#FF9800")
        self.start_btn.config(state=tk.DISABLED)
        self.log("启动屏幕实时检测...")
        self.log("提示：按 'Q' 键可快速退出检测窗口")
        
        self.screen_detection_thread = threading.Thread(target=self.screen_detection_loop, daemon=True)
        self.screen_detection_thread.start()

    def stop_screen_detection(self):
        """停止屏幕检测"""
        self.screen_detection_active = False
        # 在主线程中更新UI
        self.root.after(0, lambda: self.screen_btn.config(text="屏幕检测", bg="#2196F3"))
        self.root.after(0, lambda: self.start_btn.config(state=tk.NORMAL))
        self.root.after(0, lambda: self.log("屏幕检测已停止"))
        # 在主线程中关闭叠加层窗口
        self.root.after(0, self.close_overlay)

    def _print_window_state(self, label):
        """打印窗口状态调试信息（调试用）"""
        pass

    def create_overlay_window(self, width, height):
        """创建叠加层窗口（在主线程中调用）"""
        # 保存主窗口的几何信息
        main_geometry = self.root.geometry()
        
        # 关闭已存在的叠加层窗口
        self.close_overlay()
        
        # 创建 Toplevel 窗口（全局已是 System DPI Aware，不需要再临时切换）
        self.overlay_window = tk.Toplevel()
        self.overlay_window.title("")
        self.overlay_window.geometry(f"{width}x{height}+0+0")
        self.overlay_window.overrideredirect(True)
        self.overlay_window.attributes('-topmost', True)
        self.overlay_window.attributes('-transparentcolor', 'black')
        self.overlay_window.configure(bg='black')
        
        # 防止窗口被垃圾回收 - 保持引用
        self.overlay_window.protocol("WM_DELETE_WINDOW", self.close_overlay)
        
        # 创建画布
        self.overlay_canvas = tk.Canvas(self.overlay_window, width=width, height=height,
                                        bg='black', highlightthickness=0)
        self.overlay_canvas.pack()
        
        # 添加提示标签
        tip_label = tk.Label(self.overlay_window, text="YOLO 屏幕检测运行中",
                            bg='black', fg='#00FF00', font=("Arial", 10))
        tip_label.place(relx=0.5, y=10, anchor='n')
        
        # 预创建 Canvas 对象池（矩形框、标签背景、标签文字），避免每帧重建
        self.overlay_items = []
        for _ in range(30):
            rect = self.overlay_canvas.create_rectangle(0, 0, 0, 0, outline='#00FF00', width=2, state='hidden')
            bg = self.overlay_canvas.create_rectangle(0, 0, 0, 0, fill='#00FF00', outline='', state='hidden')
            text = self.overlay_canvas.create_text(0, 0, text='', fill='black', font=('Arial', 10), anchor='w', state='hidden')
            self.overlay_items.append((rect, bg, text))
        
        # 强制更新窗口确保显示
        self.overlay_window.update_idletasks()
        self.overlay_window.lift()
        self.overlay_window.attributes('-topmost', True)
        
        # 恢复主窗口几何信息
        self.root.geometry(main_geometry)

    def update_overlay(self, boxes, names, img_width, img_height):
        """更新叠加层（在主线程中调用）——使用对象池避免重建"""
        if not self.overlay_window or not self.overlay_canvas:
            return
        
        # 获取画布尺寸
        canvas_width = self.overlay_canvas.winfo_width()
        canvas_height = self.overlay_canvas.winfo_height()
        
        # 计算缩放比例（检测是在缩小图上做的，映射回全屏画布）
        scale_x = canvas_width / img_width
        scale_y = canvas_height / img_height
        
        # 如果没有目标或目标数量超过对象池，隐藏所有对象
        if boxes is None or len(boxes) == 0:
            for rect, bg, text in self.overlay_items:
                self.overlay_canvas.itemconfig(rect, state='hidden')
                self.overlay_canvas.itemconfig(bg, state='hidden')
                self.overlay_canvas.itemconfig(text, state='hidden')
            return
        
        # 更新每个检测框（复用对象池）
        for i, box in enumerate(boxes):
            if i >= len(self.overlay_items):
                break
            rect, bg, text_item = self.overlay_items[i]
            
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = names[cls_id] if names and cls_id in names else f"class_{cls_id}"
            
            # 获取边界框坐标 (xyxy格式)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            # 缩放到画布尺寸
            x1, y1 = x1 * scale_x, y1 * scale_y
            x2, y2 = x2 * scale_x, y2 * scale_y
            
            # 更新矩形框位置和显示
            self.overlay_canvas.coords(rect, x1, y1, x2, y2)
            self.overlay_canvas.itemconfig(rect, state='normal')
            
            # 更新标签
            label = f"{class_name} {conf:.2f}"
            tw = len(label) * 8
            self.overlay_canvas.coords(bg, x1, y1-20, x1+tw, y1)
            self.overlay_canvas.itemconfig(bg, state='normal')
            
            self.overlay_canvas.coords(text_item, x1+4, y1-10)
            self.overlay_canvas.itemconfig(text_item, text=label, state='normal')
        
        # 隐藏未使用的对象
        for j in range(len(boxes), len(self.overlay_items)):
            rect, bg, text = self.overlay_items[j]
            self.overlay_canvas.itemconfig(rect, state='hidden')
            self.overlay_canvas.itemconfig(bg, state='hidden')
            self.overlay_canvas.itemconfig(text, state='hidden')

    def screen_detection_loop(self):
        """屏幕检测主循环"""
        try:
            # 加载模型
            model_path = self.model_path.get()
            device = 'cuda:0' if self.gpu_enabled.get() and torch.cuda.is_available() else 'cpu'
            model = YOLO(model_path)
            if device.startswith('cuda'):
                model.to(device)
            
            # 解析类别过滤
            classes = None
            if self.classes_str.get().strip():
                try:
                    classes = [int(c.strip()) for c in self.classes_str.get().split(',') if c.strip()]
                except:
                    classes = None
            
            # 初始化屏幕捕获
            frame_count = 0
            overlay_created = False
            
            # 降采样目标宽度（保持宽高比），大幅降低内存带宽和推理开销
            DETECT_WIDTH = 640
            
            with mss.MSS() as sct:
                monitor = sct.monitors[1]  # 主屏幕
                monitor_width = monitor["width"]
                monitor_height = monitor["height"]
                
                self.log(f"屏幕检测运行中... FPS: {self.screen_fps.get():.1f}，点击「停止检测」结束")
                
                while self.screen_detection_active:
                    # 捕获屏幕
                    screenshot = sct.grab(monitor)
                    frame = np.array(screenshot)
                    orig_height, orig_width = frame.shape[:2]
                    
                    # 降采样 + 颜色转换：先缩小（4通道），再转BGR，减少颜色转换像素量约90%
                    if orig_width > DETECT_WIDTH:
                        scale = DETECT_WIDTH / orig_width
                        detect_width = DETECT_WIDTH
                        detect_height = int(orig_height * scale)
                        small = cv2.resize(frame, (detect_width, detect_height), interpolation=cv2.INTER_LINEAR)
                        detect_frame = cv2.cvtColor(small, cv2.COLOR_BGRA2BGR)
                    else:
                        detect_frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                        detect_width, detect_height = orig_width, orig_height
                    
                    # 推理（no_grad 确保不保留计算图）
                    with torch.no_grad():
                        results = model.predict(
                            source=detect_frame,
                            conf=self.conf_thresh.get(),
                            iou=self.iou_thresh.get(),
                            device=device,
                            classes=classes,
                            save=False,
                            verbose=False
                        )
                    
                    result = results[0]
                    boxes = result.boxes
                    
                    # 创建叠加层窗口（只执行一次）
                    if not overlay_created:
                        self.root.after(0, lambda: self.create_overlay_window(monitor_width, monitor_height))
                        overlay_created = True
                    
                    # 提交叠加层更新：如果上一帧还没处理完，跳过避免堆积
                    if not self._overlay_pending:
                        self._overlay_pending = True
                        def update_overlay_callback(b=boxes, n=result.names, w=detect_width, h=detect_height):
                            self._overlay_pending = False
                            self.update_overlay(b, n, w, h)
                        self.root.after(0, update_overlay_callback)
                    
                    # 记录检测信息（每30帧记录一次，避免日志过多）
                    frame_count += 1
                    if frame_count % 30 == 0:
                        if boxes is not None and len(boxes) > 0:
                            self.log(f"屏幕检测: 发现 {len(boxes)} 个目标")
                        else:
                            self.log("屏幕检测: 未发现目标")
                    
                    # 显式释放每帧的大对象引用，避免内存堆积
                    try:
                        del screenshot, frame, small, detect_frame, results, result, boxes
                    except NameError:
                        pass
                    
                    # 根据设置的 FPS 计算休眠时间
                    fps = self.screen_fps.get()
                    if fps > 0:
                        time.sleep(1.0 / fps)
                    else:
                        time.sleep(0.033)
            
            self.log(f"屏幕检测结束，共检测 {frame_count} 帧")
            
        except Exception as e:
            self.log(f"屏幕检测出错: {str(e)}")
        finally:
            self.screen_detection_active = False
            # 在主线程中关闭叠加层和更新UI
            self.root.after(0, self.close_overlay)
            self.root.after(0, lambda: self.screen_btn.config(text="屏幕检测", bg="#2196F3"))
            self.root.after(0, lambda: self.start_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.log("屏幕检测已退出"))

    def close_overlay(self):
        """关闭叠加层窗口"""
        if self.overlay_window:
            try:
                # 移除 protocol 绑定避免递归
                self.overlay_window.protocol("WM_DELETE_WINDOW", lambda: None)
                self.overlay_window.destroy()
            except tk.TclError:
                # 窗口已被销毁或不存在
                pass
            except Exception:
                pass
            finally:
                self.overlay_window = None
                self.overlay_canvas = None
                self.overlay_items = []

    def _load_model(self):
        """加载YOLO模型，返回模型和设备信息"""
        model_path = self.clean_path(self.model_path.get())
        if not model_path:
            raise ValueError("请先选择模型文件")
        self.log(f"加载模型: {model_path}")
        device = 'cuda:0' if self.gpu_enabled.get() and torch.cuda.is_available() else 'cpu'
        self.log(f"使用设备: {device}")
        model = YOLO(model_path)
        if device.startswith('cuda'):
            model.to(device)
            self.log(f"模型已加载到GPU: {torch.cuda.get_device_name(0)}")
        else:
            model.to('cpu')
            self.log("模型已加载到CPU")
        return model, device

    def _parse_classes(self):
        """解析类别过滤设置"""
        if self.classes_str.get().strip():
            try:
                classes = [int(c.strip()) for c in self.classes_str.get().split(',') if c.strip()]
                self.log(f"只检测类别: {classes}")
                return classes
            except ValueError:
                self.log("类别解析错误，将检测全部类别")
        return None

    def process(self):
        try:
            self.log("开始处理...")
            # 获取并清理路径
            input_path = self.clean_path(self.input_file.get())
            save_root = self.clean_path(self.save_dir.get())

            # 验证输入文件
            if not input_path:
                messagebox.showerror("错误", "请先选择待处理文件")
                return
            if not os.path.exists(input_path):
                messagebox.showerror("错误", f"输入文件不存在: {input_path}")
                return

            # 加载模型和解析类别
            model, device = self._load_model()
            classes = self._parse_classes()

            # 确定是图片还是视频
            ext = os.path.splitext(input_path)[1].lower()
            if ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                self.process_image(input_path, save_root, model, device, classes)
            elif ext in ['.mp4', '.avi', '.mov', '.mkv']:
                self.process_video(input_path, save_root, model, device, classes)
            else:
                self.log("不支持的文件格式")
                messagebox.showerror("错误", "不支持的文件格式")
        except Exception as e:
            self.log(f"处理出错: {str(e)}")
            messagebox.showerror("错误", f"处理失败: {str(e)}")
        finally:
            # 恢复按钮状态
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)

    def process_image(self, img_path, save_root, model, device, classes):
        """处理单张图片"""
        self.log(f"处理图片: {img_path}")
        # 推理
        results = model.predict(
            source=img_path,
            conf=self.conf_thresh.get(),
            iou=self.iou_thresh.get(),
            device=device,
            classes=classes,
            save=False,            # 不自动保存，我们手动控制
            verbose=False
        )
        result = results[0]  # 单张
        orig_img = result.orig_img  # numpy array (H,W,C) BGR顺序

        # 准备保存路径（直接使用 save_root，不再创建子文件夹）
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        save_dir = save_root
        os.makedirs(save_dir, exist_ok=True)
        self.log(f"结果保存至: {save_dir}")

        # 保存带标注的图片
        annotated = result.plot()  # BGR numpy
        annotated_path = os.path.join(save_dir, f"{base_name}_annotated.jpg")
        cv2.imwrite(annotated_path, annotated)
        self.log(f"标注图片已保存: {annotated_path}")

        # 保存YOLO txt
        if self.save_yolo_txt.get():
            txt_path = os.path.join(save_dir, f"{base_name}.txt")
            self.save_yolo_format(result, txt_path, orig_img.shape)
            self.log(f"YOLO标注已保存: {txt_path}")

        # 保存裁剪目标
        if self.save_crops.get():
            crops_dir = os.path.join(save_dir, "crops")
            os.makedirs(crops_dir, exist_ok=True)
            self.save_crop_images(result, orig_img, crops_dir, base_name)
            self.log(f"裁剪目标已保存到: {crops_dir}")

        self.log("图片处理完成！")

    def process_video(self, video_path, save_root, model, device, classes):
        """处理视频文件"""
        self.log(f"处理视频: {video_path}")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.log("无法打开视频文件")
            return

        base_name = os.path.splitext(os.path.basename(video_path))[0]
        save_dir = save_root  # 直接使用 save_root，不再创建子文件夹
        os.makedirs(save_dir, exist_ok=True)

        # 准备视频写入器（保存带标注的视频）
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps > 120:  # FPS 异常时默认30
            fps = 30.0
            self.log(f"警告: 无法读取视频FPS，使用默认值 {fps}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if width <= 0 or height <= 0:
            self.log("错误: 无法读取视频尺寸")
            cap.release()
            return
        
        out_video_path = os.path.join(save_dir, f"{base_name}_annotated.mp4")
        
        # 尝试多种编码器，提高兼容性
        fourcc_codes = ['mp4v', 'avc1', 'XVID', 'MJPG']
        out = None
        for codec in fourcc_codes:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            out = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))
            if out.isOpened():
                self.log(f"使用编码器: {codec}")
                break
        
        if out is None or not out.isOpened():
            self.log(f"错误: 无法创建视频写入器，请检查编码器支持")
            cap.release()
            return

        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            total_frames = None  # 无法获取总帧数
        self.log(f"开始逐帧检测... 总帧数: {total_frames if total_frames else '未知'}")

        # 如果保存裁剪目标，需要每个帧单独存放
        if self.save_crops.get():
            crops_base_dir = os.path.join(save_dir, "crops")
            os.makedirs(crops_base_dir, exist_ok=True)
        if self.save_yolo_txt.get():
            txt_base_dir = os.path.join(save_dir, "labels")
            os.makedirs(txt_base_dir, exist_ok=True)

        while True:
            # 检查终止标志
            if self.stop_flag.is_set():
                self.log("处理已终止")
                break

            ret, frame = cap.read()
            if not ret:
                break

            # 推理
            results = model.predict(
                source=frame,
                conf=self.conf_thresh.get(),
                iou=self.iou_thresh.get(),
                device=device,
                classes=classes,
                save=False,
                verbose=False
            )
            result = results[0]
            annotated_frame = result.plot()  # BGR
            out.write(annotated_frame)

            # 记录每帧详细检测信息
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                num_objects = len(boxes)
                class_ids = [int(box.cls[0]) for box in boxes]
                confs = [float(box.conf[0]) for box in boxes]
                avg_conf = sum(confs) / len(confs)
                max_conf = max(confs)
                min_conf = min(confs)
                
                # 统计各类别数量
                class_counts = {}
                for cls_id in class_ids:
                    class_name = result.names[cls_id]
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                class_info = ", ".join([f"{name}:{count}" for name, count in class_counts.items()])
                
                progress = f" ({frame_count/total_frames*100:.1f}%)" if total_frames else ""
                # 第一帧使用log，后续使用log_replace刷新
                if frame_count == 0:
                    self.log(f"帧 {frame_count:06d}{progress}: 检测到 {num_objects} 个目标 | 类别: {class_info} | 置信度: 平均{avg_conf:.3f}/最高{max_conf:.3f}/最低{min_conf:.3f}")
                else:
                    self.log_replace(f"帧 {frame_count:06d}{progress}: 检测到 {num_objects} 个目标 | 类别: {class_info} | 置信度: 平均{avg_conf:.3f}/最高{max_conf:.3f}/最低{min_conf:.3f}")
            else:
                progress = f" ({frame_count/total_frames*100:.1f}%)" if total_frames else ""
                if frame_count == 0:
                    self.log(f"帧 {frame_count:06d}{progress}: 未检测到目标")
                else:
                    self.log_replace(f"帧 {frame_count:06d}{progress}: 未检测到目标")

            # 保存YOLO txt（每帧一个）
            if self.save_yolo_txt.get():
                txt_filename = f"{base_name}_frame_{frame_count:06d}.txt"
                txt_path = os.path.join(txt_base_dir, txt_filename)
                self.save_yolo_format(result, txt_path, frame.shape)

            # 保存裁剪目标（每帧每个目标）
            if self.save_crops.get():
                self.save_crop_images(result, frame, crops_base_dir, f"{base_name}_frame_{frame_count:06d}")

            frame_count += 1
            if frame_count % 100 == 0:
                self.log(f"已处理 {frame_count} 帧...")

        cap.release()
        out.release()
        self.log("")  # 换行，结束刷新模式
        self.log(f"视频处理完成！共 {frame_count} 帧。")
        self.log(f"标注视频保存至: {out_video_path}")
        if self.save_yolo_txt.get():
            self.log(f"YOLO标注保存至: {txt_base_dir}")
        if self.save_crops.get():
            self.log(f"裁剪目标保存至: {crops_base_dir}")

    def save_yolo_format(self, result, txt_path, img_shape):
        """保存YOLO格式的标注文件（归一化坐标）"""
        if result.boxes is None:
            # 没有检测目标，创建空文件或跳过
            with open(txt_path, 'w') as f:
                pass
            return
        h, w = img_shape[:2]
        with open(txt_path, 'w') as f:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                # xywh 归一化
                xywh = box.xywhn[0].tolist()  # [cx, cy, w, h] normalized
                line = f"{cls_id} {xywh[0]:.6f} {xywh[1]:.6f} {xywh[2]:.6f} {xywh[3]:.6f}\n"
                f.write(line)

    def save_crop_images(self, result, orig_img, save_dir, prefix):
        """保存每个检测框的裁剪图片"""
        if result.boxes is None:
            return
        for i, box in enumerate(result.boxes):
            # 获取绝对坐标 (x1,y1,x2,y2)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            # 裁剪
            crop = orig_img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            crop_filename = f"{prefix}_crop_{i}_cls{cls_id}_conf{conf:.2f}.jpg"
            crop_path = os.path.join(save_dir, crop_filename)
            cv2.imwrite(crop_path, crop)


if __name__ == "__main__":
    # Windows: 设置高 DPI 感知，使程序从启动就使用系统 DPI（如 144）
    try:
        import ctypes
        # SYSTEM_AWARE 让程序使用系统 DPI，而不是 UNAWARE 的 96 DPI
        DPI_AWARENESS_CONTEXT_SYSTEM_AWARE = ctypes.c_void_p(-2)
        ctypes.windll.user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_SYSTEM_AWARE)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    
    root = tk.Tk()
    
    # 根据系统 DPI 调整 tk scaling，保持控件大小合适
    try:
        import ctypes
        hdc = ctypes.windll.user32.GetDC(0)
        dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)  # LOGPIXELSX
        ctypes.windll.user32.ReleaseDC(0, hdc)
        if dpi > 0:
            # 默认 scaling 为 1.0（96 DPI 时），按比例调整
            scale = dpi / 96.0
            root.tk.call('tk', 'scaling', scale)
    except Exception:
        pass
    
    app = YOLODetectorApp(root)
    
    # 窗口关闭时保存配置
    def on_closing():
        app.save_config()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()