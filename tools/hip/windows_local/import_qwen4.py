"""Offline two-shard Qwen4 import, using the same converter as the desktop manager."""
import sys,os,hashlib,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
BF16='7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49'
Q8='537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e'
SUFFIX='-00001-of-00002.gguf'
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def select(path):
 if path.is_dir():
  options=sorted(path.glob('*'+SUFFIX))
  if len(options)!=1:raise ValueError('目录中必须只有一套双分片模型。若有多套，请直接拖入所需的 00001 文件。')
  path=options[0]
 if not path.is_file() or not path.name.lower().endswith(SUFFIX):raise ValueError('请指定 Qwen4-35B-A3B 的 00001-of-00002.gguf 文件或模型文件夹。')
 return path.resolve()
def main():
 parser=argparse.ArgumentParser(description='导入 Qwen4-35B-A3B 双分片模型')
 parser.add_argument('source',nargs='?');parser.add_argument('ple',nargs='?');parser.add_argument('--check',action='store_true');parser.add_argument('--original',action='store_true',help='使用原始第二分片')
 args=parser.parse_args()
 path=args.source or input('请粘贴模型目录或第一分片的完整路径，然后回车：').strip().strip('"')
 if not path:raise ValueError('没有选择模型。')
 first=select(Path(path));second=Path(args.ple).resolve() if args.ple else first.with_name(first.name[:-len(SUFFIX)]+'-00002-of-00002.gguf')
 if not second.is_file():raise ValueError('未找到配套的第二分片。可在管理器中手动指定 ngram-Q8 文件。')
 kind=core.inspect(first,second);shared=core.MODELS/'GSQ/ple.gguf'
 if not args.original and not args.ple and kind=='BF16' and shared.is_file():
  print('校验 PLE 内容，只有匹配已验证的 GSQ 表时才共享 Q8。',flush=True)
  if digest(second)==BF16 and digest(shared)==Q8:second=shared
 print('主模型：',first,'\nPLE：',second,'\n格式：',core.inspect(first,second),flush=True)
 if not args.check:core.add(first,second)
if __name__=='__main__':
 try:main()
 except Exception as e:print('导入失败：',e,file=sys.stderr);sys.exit(1)
