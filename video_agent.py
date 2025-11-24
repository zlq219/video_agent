# video_agent.py
import os
import sys
import argparse
from video_agent_base import VideoAgentBase


def main():
    parser = argparse.ArgumentParser(description='VideoAgent - 本地视频语音转文字工具')
    parser.add_argument('video_path', help='视频文件路径')
    parser.add_argument('--model', '-m', default='base',
                        choices=['tiny', 'base', 'small', 'medium', 'large'],
                        help='语音识别模型 (默认: base)')
    parser.add_argument('--output', '-o', help='输出文件路径')
    parser.add_argument('--language', help='指定语言 (如: zh, en)')
    parser.add_argument('--task', choices=['transcribe', 'translate'],
                        default='transcribe', help='任务类型 (默认: transcribe)')
    parser.add_argument('--no-polish', action='store_true',
                        help='使用更快的处理模式（可能降低质量）')

    args = parser.parse_args()

    # 检查文件是否存在
    if not os.path.exists(args.video_path):
        print(f"错误: 视频文件不存在: {args.video_path}")
        return

    # 初始化语音识别器
    agent = VideoAgentBase(model_size=args.model)

    # 准备转录参数
    transcribe_kwargs = {
        "language": args.language,
        "task": args.task
    }

    # 如果使用 no-polish 模式，添加优化参数
    if getattr(args, 'no_polish', False):
        print("[VideoAgent] 使用快速模式 (no-polish)")
        transcribe_kwargs.update({
            "temperature": 0,
            "best_of": 1,
            "compression_ratio_threshold": 2.4
        })

    # 过滤掉None值
    transcribe_kwargs = {k: v for k, v in transcribe_kwargs.items() if v is not None}

    # 执行语音转文字
    print(f"[VideoAgent] 开始处理: {args.video_path}")
    print(f"[VideoAgent] 使用模型: {args.model}, 任务: {args.task}")

    result = agent.transcribe_video(args.video_path, **transcribe_kwargs)

    # 处理结果
    if result["status"] == "success":
        output_file = agent.save_transcription(result, args.output)
        print(f"\n=== 识别完成 ===")
        print(f"模型: {result['model']}")
        print(f"语言: {result['language']}")
        print(f"任务: {result.get('task', 'transcribe')}")
        print(f"输出文件: {output_file}")
        print(f"文本长度: {len(result['text'])} 字符")

        # 显示文本预览
        if result['text']:
            print(f"\n识别文本预览:")
            print("-" * 50)
            preview = result['text'][:500] + "..." if len(result['text']) > 500 else result['text']
            print(preview)
        else:
            print("\n警告: 未识别到任何文本")

    else:
        print(f"\n=== 识别失败 ===")
        print(f"错误: {result['message']}")


if __name__ == "__main__":
    main()