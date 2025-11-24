# video_agent_base.py
import os
import whisper
import torch
from typing import Dict, List, Optional
import json
from datetime import datetime


class VideoAgentBase:
    def __init__(self, model_size: str = "base"):
        """
        初始化语音识别模型

        Args:
            model_size: 模型大小 - "tiny", "base", "small", "medium", "large"
        """
        self.model_size = model_size
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.supported_models = ["tiny", "base", "small", "medium", "large"]
        print(f"[VideoAgent] 使用设备: {self.device}, 模型: {model_size}")

    def load_model(self) -> bool:
        """加载语音识别模型"""
        try:
            if self.model_size not in self.supported_models:
                print(f"[VideoAgent] 不支持的模型: {self.model_size}")
                return False

            print(f"[VideoAgent] 正在加载 {self.model_size} 模型...")
            self.model = whisper.load_model(self.model_size, device=self.device)
            print(f"[VideoAgent] 模型加载成功")
            return True
        except Exception as e:
            print(f"[VideoAgent] 模型加载失败: {e}")
            return False

    def get_available_models(self) -> List[str]:
        """获取可用模型列表"""
        return self.supported_models

    def transcribe_video(self, video_path: str, language: str = None,
                         task: str = "transcribe", **kwargs) -> Dict:
        """
        对视频进行语音转文字

        Args:
            video_path: 视频文件路径
            language: 指定语言 (如: zh, en)
            task: 任务类型 (transcribe/translate)
            **kwargs: 其他whisper转录参数

        Returns:
            Dict: 识别结果
        """
        if not os.path.exists(video_path):
            return {"status": "error", "message": f"视频文件不存在: {video_path}"}

        # 确保模型已加载
        if self.model is None:
            if not self.load_model():
                return {"status": "error", "message": "模型加载失败"}

        try:
            # 准备转录参数
            transcribe_kwargs = {
                "task": task,
                "verbose": False  # 减少控制台输出
            }

            if language:
                transcribe_kwargs["language"] = language

            # 合并额外参数（包括no-polish相关参数）
            transcribe_kwargs.update(kwargs)

            print(f"[VideoAgent] 开始语音识别...")
            result = self.model.transcribe(video_path, **transcribe_kwargs)

            # 格式化结果
            formatted_result = {
                "status": "success",
                "model": self.model_size,
                "video_path": video_path,
                "text": result["text"].strip(),
                "segments": result.get("segments", []),
                "language": result.get("language", "unknown"),
                "task": task
            }

            print(f"[VideoAgent] 识别完成, 语言: {formatted_result['language']}")
            return formatted_result

        except Exception as e:
            return {"status": "error", "message": f"语音识别失败: {str(e)}"}

    def save_transcription(self, result: Dict, output_path: str = None) -> str:
        """
        保存识别结果

        Args:
            result: 识别结果
            output_path: 输出文件路径

        Returns:
            str: 输出文件路径
        """
        if result["status"] != "success":
            return None

        if output_path is None:
            video_name = os.path.splitext(os.path.basename(result["video_path"]))[0]
            output_path = f"{video_name}_{self.model_size}_transcription.txt"

        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(f"视频文件: {result['video_path']}\n")
                f.write(f"识别模型: {result['model']}\n")
                f.write(f"识别语言: {result['language']}\n")
                f.write(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"任务类型: {result.get('task', 'transcribe')}\n")
                f.write("=" * 60 + "\n\n")
                f.write(result["text"] + "\n\n")

                # 如果有分段信息，也保存
                if result.get("segments"):
                    f.write("\n" + "=" * 60 + "\n")
                    f.write("分段详情 (带时间戳):\n")
                    for segment in result["segments"]:
                        start = segment["start"]
                        end = segment["end"]
                        f.write(f"\n[{start:.2f}s - {end:.2f}s]: {segment['text'].strip()}\n")

            print(f"[VideoAgent] 结果已保存: {output_path}")
            return output_path

        except Exception as e:
            print(f"[VideoAgent] 保存结果失败: {e}")
            return None

    def get_video_info(self, video_path: str) -> Dict:
        """获取视频文件信息"""
        if not os.path.exists(video_path):
            return {"error": "文件不存在"}

        try:
            import subprocess
            import json

            # 使用ffprobe获取视频信息
            cmd = [
                'ffprobe', '-v', 'quiet', '-print_format', 'json',
                '-show_format', '-show_streams', video_path
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                info = json.loads(result.stdout)
                return info
            else:
                return {"error": "无法获取视频信息"}

        except Exception as e:
            return {"error": f"获取视频信息失败: {e}"}