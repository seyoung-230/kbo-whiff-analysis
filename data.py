# pip install datasets pandas
from datasets import load_dataset
ds = load_dataset("slothman3878/kbo_playbyplay", split="train")
df = ds.to_pandas()
df.to_parquet("kbo_pitches.parquet")   # 다음부터는 이 파일만 읽기
print(df.shape)
print(df.columns.tolist())