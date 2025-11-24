# video_agent_gui_final.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import os
import threading
import whisper
import torch
from datetime import datetime


class VideoAgentGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("VideoAgent - 视频语音转文字")
        self.root.geometry("900x700")

        # 初始化变量
        self.agent = None
        self.current_task = None
        self.current_result = None

        # 可用模型
        self.supported_models = ["tiny", "base", "small", "medium", "large"]

        self.setup_ui()

    def setup_ui(self):
        """设置用户界面"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 标题
        title_label = ttk.Label(main_frame, text="视频语音转文字工具",
                                font=("Arial", 16, "bold"))
        title_label.pack(pady=10)

        # 配置区域
        config_frame = ttk.LabelFrame(main_frame, text="配置", padding="10")
        config_frame.pack(fill=tk.X, pady=10)

        # 视频文件选择
        file_frame = ttk.Frame(config_frame)
        file_frame.pack(fill=tk.X, pady=5)

        ttk.Label(file_frame, text="视频文件:").pack(side=tk.LEFT, padx=5)
        self.file_path = tk.StringVar()
        file_entry = ttk.Entry(file_frame, textvariable=self.file_path, width=60)
        file_entry.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        ttk.Button(file_frame, text="浏览", command=self.browse_file).pack(side=tk.LEFT, padx=5)

        # 模型和语言选择
        model_lang_frame = ttk.Frame(config_frame)
        model_lang_frame.pack(fill=tk.X, pady=5)

        # 模型选择
        ttk.Label(model_lang_frame, text="识别模型:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.model_var = tk.StringVar(value="base")
        model_combo = ttk.Combobox(model_lang_frame, textvariable=self.model_var,
                                   values=self.supported_models, width=15)
        model_combo.grid(row=0, column=1, sticky=tk.W, padx=5)

        # 语言选择
        ttk.Label(model_lang_frame, text="语言:").grid(row=0, column=2, sticky=tk.W, padx=5)
        self.language_var = tk.StringVar(value="自动检测")
        language_combo = ttk.Combobox(model_lang_frame, textvariable=self.language_var,
                                      values=["自动检测", "zh", "en", "ja", "ko"],
                                      width=15)
        language_combo.grid(row=0, column=3, sticky=tk.W, padx=5)

        # 任务类型
        ttk.Label(model_lang_frame, text="任务:").grid(row=0, column=4, sticky=tk.W, padx=5)
        self.task_var = tk.StringVar(value="transcribe")
        ttk.Radiobutton(model_lang_frame, text="转录", variable=self.task_var,
                        value="transcribe").grid(row=0, column=5, sticky=tk.W)
        ttk.Radiobutton(model_lang_frame, text="翻译", variable=self.task_var,
                        value="translate").grid(row=0, column=6, sticky=tk.W, padx=5)

        # 快速模式复选框
        self.no_polish_var = tk.BooleanVar()
        no_polish_check = ttk.Checkbutton(model_lang_frame, text="快速模式",
                                          variable=self.no_polish_var)
        no_polish_check.grid(row=0, column=7, sticky=tk.W, padx=5)

        # 控制按钮区域
        button_frame = ttk.Frame(config_frame)
        button_frame.pack(fill=tk.X, pady=10)

        self.process_btn = ttk.Button(button_frame, text="开始转换",
                                      command=self.start_processing)
        self.process_btn.pack(side=tk.LEFT, padx=5)

        self.cancel_btn = ttk.Button(button_frame, text="取消",
                                     command=self.cancel_processing, state="disabled")
        self.cancel_btn.pack(side=tk.LEFT, padx=5)

        ttk.Button(button_frame, text="保存结果", command=self.save_results).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="复制文本", command=self.copy_to_clipboard).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="清空", command=self.clear_results).pack(side=tk.LEFT, padx=5)

        # 进度显示
        self.progress = ttk.Progressbar(config_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X, pady=5)

        self.status_var = tk.StringVar(value="就绪")
        status_label = ttk.Label(config_frame, textvariable=self.status_var)
        status_label.pack(pady=5)

        # 结果显示区域
        result_frame = ttk.LabelFrame(main_frame, text="识别结果", padding="10")
        result_frame.pack(fill=tk.BOTH, expand=True, pady=10)

        # 结果文本框
        self.result_text = scrolledtext.ScrolledText(result_frame, wrap=tk.WORD,
                                                     font=("Microsoft YaHei", 10))
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # 底部信息
        info_frame = ttk.Frame(main_frame)
        info_frame.pack(fill=tk.X, pady=5)

        self.info_var = tk.StringVar(value="选择视频文件并开始转换")
        ttk.Label(info_frame, textvariable=self.info_var, foreground="gray").pack(side=tk.LEFT)

    def browse_file(self):
        """浏览选择视频文件"""
        filename = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[
                ("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
                ("所有文件", "*.*")
            ]
        )
        if filename:
            self.file_path.set(filename)
            file_size = os.path.getsize(filename) / (1024 * 1024)  # MB
            self.info_var.set(f"已选择: {os.path.basename(filename)} ({file_size:.1f} MB)")

    def start_processing(self):
        """开始处理视频"""
        video_path = self.file_path.get()

        if not video_path or not os.path.exists(video_path):
            messagebox.showerror("错误", "请选择有效的视频文件")
            return

        # 获取参数
        model_size = self.model_var.get()
        language = self.language_var.get()
        task = self.task_var.get()
        no_polish = self.no_polish_var.get()

        # 处理语言参数
        if language == "自动检测":
            language = None

        # 更新UI状态
        self.process_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.progress.start(10)
        self.status_var.set("正在初始化...")
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "正在加载模型和处理视频，请稍候...\n")

        # 在新线程中处理
        self.current_task = threading.Thread(
            target=self.process_video,
            args=(video_path, model_size, language, task, no_polish)
        )
        self.current_task.daemon = True
        self.current_task.start()

    def process_video(self, video_path, model_size, language, task, no_polish):
        """处理视频的线程函数"""
        try:
            # 初始化识别器
            self.status_var.set("正在加载模型...")
            self.update_result_text("正在加载模型和处理视频，请稍候...\n")

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = whisper.load_model(model_size, device=device)

            self.update_result_text(f"模型加载成功，开始处理视频...\n")

            # 更新状态
            self.status_var.set("正在转录音频...")

            # 执行语音识别
            transcribe_kwargs = {"task": task, "verbose": False}
            if language:
                transcribe_kwargs["language"] = language

            # 如果使用快速模式，添加相应参数
            if no_polish:
                transcribe_kwargs.update({
                    "temperature": 0,
                    "best_of": 1,
                    "compression_ratio_threshold": 2.4
                })

            result = model.transcribe(video_path, **transcribe_kwargs)

            # 格式化结果
            formatted_result = {
                "status": "success",
                "model": model_size,
                "video_path": video_path,
                "text": result["text"].strip(),
                "segments": result.get("segments", []),
                "language": result.get("language", "unknown"),
                "task": task
            }

            # 在主线程中更新UI
            self.root.after(0, self.processing_complete, formatted_result)

        except Exception as e:
            error_result = {
                "status": "error",
                "message": str(e)
            }
            self.root.after(0, self.processing_complete, error_result)

    def update_result_text(self, text):
        """在线程中更新结果文本"""

        def update():
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, text)
            self.result_text.see(tk.END)
            self.root.update()

        self.root.after(0, update)

    def processing_complete(self, result):
        """处理完成回调"""
        # 停止进度条，恢复按钮
        self.progress.stop()
        self.process_btn.config(state="normal")
        self.cancel_btn.config(state="disabled")

        if result["status"] == "success":
            self.status_var.set("转换完成")
            self.current_result = result

            # 清空并只显示纯净文本
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, result["text"])

            self.info_var.set(f"转换完成! 识别到 {len(result['text'])} 个字符")

        else:
            self.status_var.set("转换失败")
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, f"处理失败: {result['message']}")
            self.info_var.set("转换失败")

    def copy_to_clipboard(self):
        """复制文本到剪贴板"""
        if not self.current_result:
            messagebox.showwarning("警告", "没有可复制的文本")
            return

        text = self.current_result["text"]
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.info_var.set("文本已复制到剪贴板")
        messagebox.showinfo("成功", "文本已复制到剪贴板")

    def cancel_processing(self):
        """取消处理"""
        self.status_var.set("操作取消")
        self.progress.stop()
        self.process_btn.config(state="normal")
        self.cancel_btn.config(state="disabled")
        self.info_var.set("用户取消操作")

    def clear_results(self):
        """清空结果"""
        self.result_text.delete(1.0, tk.END)
        self.current_result = None
        self.info_var.set("结果已清空")

    def save_results(self):
        """保存结果"""
        if not self.current_result:
            messagebox.showwarning("警告", "没有可保存的结果")
            return

        # 选择保存路径
        video_name = os.path.splitext(os.path.basename(self.current_result["video_path"]))[0]
        default_name = f"{video_name}_transcription.txt"

        filename = filedialog.asksaveasfilename(
            title="保存识别结果",
            initialfile=default_name,
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )

        if filename:
            try:
                # 只保存纯净文本，不包含任何元数据
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(self.current_result["text"])

                messagebox.showinfo("成功", f"结果已保存到:\n{filename}")
                self.info_var.set(f"结果已保存: {os.path.basename(filename)}")

            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {e}")


def main():
    # 检查依赖
    try:
        import whisper
        import torch
    except ImportError as e:
        print(f"缺少依赖: {e}")
        print("请安装: pip install openai-whisper torch")
        return

    root = tk.Tk()
    app = VideoAgentGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()