# generate_highlight.py
import sys
import subprocess
import shlex

from run_on_video.run import MomentDETRPredictor

def cut_segment_ffmpeg(input_path, output_path, start_sec, end_sec):
    """ffmpeg で指定区間だけ切り出して新しい動画を作る"""
    duration = end_sec - start_sec
    # -ss → 開始位置, -t → 長さ
    cmd = f'ffmpeg -y -i {shlex.quote(input_path)} -ss {start_sec:.3f} -t {duration:.3f} -c copy {shlex.quote(output_path)}'
    print("[ffmpeg]", cmd)
    subprocess.run(cmd, shell=True, check=True)

def main():
    if len(sys.argv) < 4:
        print("Usage: python generate_highlight.py <video_path> <query_text> <output_path> [device]")
        print("Example:")
        print('  python generate_highlight.py input.mp4 "When does the player score?" highlight.mp4 cpu')
        sys.exit(1)

    video_path = sys.argv[1]
    query_text = sys.argv[2]
    output_path = sys.argv[3]
    device = sys.argv[4] if len(sys.argv) >= 5 else "cuda"

    ckpt_path = "run_on_video/moment_detr_ckpt/model_best.ckpt"
    clip_model_name_or_path = "ViT-B/32"

    print("Building Moment-DETR predictor...")
    predictor = MomentDETRPredictor(
        ckpt_path=ckpt_path,
        clip_model_name_or_path=clip_model_name_or_path,
        device=device,
    )

    print("Running Moment-DETR...")
    preds = predictor.localize_moment(
        video_path=video_path,
        query_list=[query_text],
    )
    pred = preds[0]

    # 一番スコアの高い区間だけ使う
    top_window = pred["pred_relevant_windows"][0]
    start_sec, end_sec, score = top_window
    print(f"Top predicted window: start={start_sec:.3f}, end={end_sec:.3f}, score={score:.4f}")

    print("Cutting highlight clip with ffmpeg...")
    cut_segment_ffmpeg(video_path, output_path, start_sec, end_sec)

    print("Done!")
    print(f"Saved highlight video to: {output_path}")

if __name__ == "__main__":
    main()
