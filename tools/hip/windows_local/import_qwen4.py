"""Offline two-shard Qwen4 import, using the same converter as the desktop manager."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
SUFFIX='-00001-of-00002.gguf'
def select(path,allow_arbitrary_gguf=False):
 if path.is_dir():
  options=sorted(path.glob('*'+SUFFIX))
  if len(options)!=1:raise ValueError('目录中必须只有一套双分片模型。若有多套，请直接拖入所需的 00001 文件。')
  path=options[0]
 valid=path.name.lower().endswith('.gguf') if allow_arbitrary_gguf else path.name.lower().endswith(SUFFIX)
 if not path.is_file() or not valid:raise ValueError('请指定 Qwen4-35B-A3B 的第一分片 GGUF 文件或模型文件夹；指定第二参数 PLE 时第一参数可使用任意 GGUF 文件名。')
 return path.resolve()
def main():
 parser=argparse.ArgumentParser(description='导入 Qwen4-35B-A3B 双分片模型')
 parser.add_argument('source',nargs='?');parser.add_argument('ple',nargs='?');parser.add_argument('--check',action='store_true');parser.add_argument('--original',action='store_true',help='兼容旧命令；按提供的第二分片导入')
 args=parser.parse_args()
 path=args.source or input('请粘贴模型目录或第一分片的完整路径，然后回车：').strip().strip('"')
 if not path:raise ValueError('没有选择模型。')
 first=select(Path(path),allow_arbitrary_gguf=bool(args.ple));second=Path(args.ple).resolve() if args.ple else first.with_name(first.name[:-len(SUFFIX)]+'-00002-of-00002.gguf')
 if not second.is_file():raise ValueError('未找到第二个 GGUF 文件。可将 Q8 PLE 文件作为第二个参数显式指定。')
 kind=core.inspect(first,second)
 print('主模型：',first,'\nPLE：',second,'\n格式：',kind,flush=True)
 if not args.check:core.add(first,second)
if __name__=='__main__':
 try:main()
 except Exception as e:print('导入失败：',e,file=sys.stderr);sys.exit(1)
