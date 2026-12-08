"""In VRAM đỉnh và tốc độ của 1 lần chạy thử (dùng trong `bash run_all.sh probe`)."""
import json
import sys

h = [json.loads(l) for l in open(f"{sys.argv[1]}/history.jsonl") if '"mem_gb"' in l]
# bỏ bước 1 (còn khởi động DataLoader), tính từ bước log thứ 2 tới cuối
a, b = h[1], h[-1]
spd = (b["time_s"] - a["time_s"]) / (b["step"] - a["step"])
print(f"   VRAM đỉnh {max(x['mem_gb'] for x in h):.1f} GB, {spd:.2f} giây/bước optimizer")
