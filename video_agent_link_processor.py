# video_agent_link_processor.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import os
import threading
import re
import whisper
import torch
import yt_dlp
import tempfile
import urllib.parse


class VideoAgentLinkProcessor:
    def __init__(self, root):
        self.root = root
        self.root.title("抖音链接语音转文字")
        self.root.geometry("800x600")

        # 初始化变量
        self.current_task = None
        self.current_result = None
        self.downloaded_video_path = None

        # 可用模型
        self.supported_models = ["tiny", "base", "small", "medium", "large"]

        self.setup_ui()

    def setup_ui(self):
        """设置用户界面"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 标题
        title_label = ttk.Label(main_frame, text="抖音链接语音转文字工具",
                                font=("Arial", 14, "bold"))
        title_label.pack(pady=10)

        # 输入区域
        input_frame = ttk.LabelFrame(main_frame, text="粘贴包含链接的文本", padding="10")
        input_frame.pack(fill=tk.X, pady=5)

        self.input_text = scrolledtext.ScrolledText(input_frame, height=4, wrap=tk.WORD,
                                                    font=("Microsoft YaHei", 9))
        self.input_text.pack(fill=tk.BOTH, expand=True)

        # 控制按钮区域
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=10)

        ttk.Button(control_frame, text="提取链接并处理", command=self.start_processing).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="粘贴剪贴板", command=self.paste_from_clipboard).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="清空输入", command=self.clear_input).pack(side=tk.LEFT, padx=5)

        # 配置区域
        config_frame = ttk.Frame(main_frame)
        config_frame.pack(fill=tk.X, pady=5)

        # 模型选择
        ttk.Label(config_frame, text="识别模型:").pack(side=tk.LEFT, padx=5)
        self.model_var = tk.StringVar(value="base")
        model_combo = ttk.Combobox(config_frame, textvariable=self.model_var,
                                   values=self.supported_models, width=10)
        model_combo.pack(side=tk.LEFT, padx=5)

        # 语言选择
        ttk.Label(config_frame, text="语言:").pack(side=tk.LEFT, padx=5)
        self.language_var = tk.StringVar(value="自动检测")
        language_combo = ttk.Combobox(config_frame, textvariable=self.language_var,
                                      values=["自动检测", "zh", "en"], width=10)
        language_combo.pack(side=tk.LEFT, padx=5)

        # 进度显示
        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X, pady=5)

        self.status_var = tk.StringVar(value="就绪")
        status_label = ttk.Label(main_frame, textvariable=self.status_var, font=("Arial", 9))
        status_label.pack(pady=2)

        # 链接显示区域
        link_frame = ttk.LabelFrame(main_frame, text="提取的链接", padding="5")
        link_frame.pack(fill=tk.X, pady=5)

        self.link_var = tk.StringVar()
        link_label = ttk.Label(link_frame, textvariable=self.link_var, foreground="blue",
                               font=("Arial", 9), wraplength=700)
        link_label.pack(fill=tk.X)

        # 结果显示区域
        result_frame = ttk.LabelFrame(main_frame, text="识别结果", padding="10")
        result_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        # 结果文本框
        self.result_text = scrolledtext.ScrolledText(result_frame, wrap=tk.WORD,
                                                     font=("Microsoft YaHei", 10))
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # 操作按钮区域
        action_frame = ttk.Frame(main_frame)
        action_frame.pack(fill=tk.X, pady=5)

        self.copy_btn = ttk.Button(action_frame, text="复制文本",
                                   command=self.copy_to_clipboard, state="disabled")
        self.copy_btn.pack(side=tk.LEFT, padx=5)

        ttk.Button(action_frame, text="保存结果", command=self.save_results).pack(side=tk.LEFT, padx=5)
        ttk.Button(action_frame, text="清空结果", command=self.clear_results).pack(side=tk.LEFT, padx=5)

    def extract_douyin_link(self, text):
        """从文本中提取抖音链接"""
        # 匹配抖音短链接模式
        patterns = [
            r'https://v\.douyin\.com/\w+/',
            r'https://www\.douyin\.com/video/\d+',
            r'https://www\.iesdouyin\.com/share/video/\d+'
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text)
            if matches:
                return matches[0]  # 返回第一个匹配的链接

        return None

    def download_douyin_video(self, url):
        """下载抖音视频"""
        try:
            # 创建临时文件
            temp_dir = tempfile.gettempdir()
            output_template = os.path.join(temp_dir, 'douyin_video_%(title)s.%(ext)s')

            ydl_opts = {
                'outtmpl': output_template,
                'format': 'best[height<=720]',  # 限制分辨率以提高下载速度
                'quiet': True,
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                self.update_status("正在获取视频信息...")
                info = ydl.extract_info(url, download=False)

                self.update_status("正在下载视频...")
                ydl.download([url])

                # 获取实际下载的文件路径
                downloaded_file = ydl.prepare_filename(info)

                return downloaded_file, info.get('title', '未知标题')

        except Exception as e:
            raise Exception(f"下载失败: {str(e)}")

    def transcribe_video(self, video_path, model_size, language):
        """转录音频为文字"""
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = whisper.load_model(model_size, device=device)

            # 准备转录参数
            transcribe_kwargs = {"verbose": False}
            if language != "自动检测":
                transcribe_kwargs["language"] = language

            self.update_status("正在转录音频...")
            result = model.transcribe(video_path, **transcribe_kwargs)

            return {
                "status": "success",
                "text": result["text"].strip(),
                "language": result.get("language", "unknown")
            }

        except Exception as e:
            return {"status": "error", "message": str(e)}

    def paste_from_clipboard(self):
        """从剪贴板粘贴内容"""
        try:
            clipboard_content = self.root.clipboard_get()
            self.input_text.delete(1.0, tk.END)
            self.input_text.insert(1.0, clipboard_content)
            self.status_var.set("已从剪贴板粘贴内容")
        except:
            self.status_var.set("剪贴板为空或无法访问")

    def clear_input(self):
        """清空输入"""
        self.input_text.delete(1.0, tk.END)
        self.link_var.set("")
        self.status_var.set("输入已清空")

    def update_status(self, message):
        """更新状态信息"""

        def update():
            self.status_var.set(message)
            self.root.update()

        self.root.after(0, update)

    def update_result_text(self, text):
        """更新结果文本"""

        def update():
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, text)
            self.result_text.see(tk.END)
            self.root.update()

        self.root.after(0, update)

    def start_processing(self):
        """开始处理"""
        input_text = self.input_text.get(1.0, tk.END).strip()

        if not input_text:
            messagebox.showwarning("警告", "请输入包含抖音链接的文本")
            return

        # 提取链接
        link = self.extract_douyin_link(input_text)
        if not link:
            messagebox.showerror("错误", "未找到有效的抖音链接")
            return

        self.link_var.set(f"提取的链接: {link}")

        # 获取参数
        model_size = self.model_var.get()
        language = self.language_var.get()
        if language == "自动检测":
            language = None

        # 更新UI状态
        self.progress.start(10)
        self.copy_btn.config(state="disabled")
        self.update_status("开始处理...")
        self.update_result_text("正在处理，请稍候...")

        # 在新线程中处理
        self.current_task = threading.Thread(
            target=self.process_link,
            args=(link, model_size, language)
        )
        self.current_task.daemon = True
        self.current_task.start()

    def process_link(self, link, model_size, language):
        """处理链接的线程函数"""
        try:
            # 步骤1: 下载视频
            self.update_status("正在下载视频...")
            video_path, video_title = self.download_douyin_video(link)
            self.downloaded_video_path = video_path

            self.update_status(f"下载完成: {video_title}")

            # 步骤2: 语音转文字
            result = self.transcribe_video(video_path, model_size, language)

            # 在主线程中更新UI
            self.root.after(0, self.processing_complete, result, video_title)

        except Exception as e:
            error_result = {"status": "error", "message": str(e)}
            self.root.after(0, self.processing_complete, error_result, "")

    def processing_complete(self, result, video_title):
        """处理完成回调"""
        # 停止进度条
        self.progress.stop()
        self.copy_btn.config(state="normal")

        if result["status"] == "success":
            self.current_result = result
            self.update_status("处理完成!")

            # 显示纯净文本
            self.update_result_text(result["text"])

            # 清理临时文件
            if self.downloaded_video_path and os.path.exists(self.downloaded_video_path):
                try:
                    os.remove(self.downloaded_video_path)
                except:
                    pass

        else:
            self.update_status("处理失败")
            self.update_result_text(f"错误: {result['message']}")

    def copy_to_clipboard(self):
        """复制文本到剪贴板"""
        if not self.current_result:
            messagebox.showwarning("警告", "没有可复制的文本")
            return

        text = self.current_result["text"]
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status_var.set("文本已复制到剪贴板")

    def clear_results(self):
        """清空结果"""
        self.result_text.delete(1.0, tk.END)
        self.current_result = None
        self.status_var.set("结果已清空")

    def save_results(self):
        """保存结果"""
        if not self.current_result:
            messagebox.showwarning("警告", "没有可保存的结果")
            return

        filename = filedialog.asksaveasfilename(
            title="保存识别结果",
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )

        if filename:
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(self.current_result["text"])

                messagebox.showinfo("成功", f"结果已保存到:\n{filename}")
                self.status_var.set(f"结果已保存: {os.path.basename(filename)}")

            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {e}")


def main():
    # 检查依赖
    try:
        import whisper
        import torch
        import yt_dlp
    except ImportError as e:
        print(f"缺少依赖: {e}")
        print("请安装: pip install openai-whisper torch yt-dlp")
        return

    root = tk.Tk()
    app = VideoAgentLinkProcessor(root)
    root.mainloop()


if __name__ == "__main__":
    main()